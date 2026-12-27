import os
import io
import sys
import json
import argparse
import calendar
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, date, timedelta
import pytz

# ================= CONFIGURATION =================
CPR_WIDTH_THRESHOLD = 0.50  # Narrow CPR < 0.50%
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = "dashboard_state.json"
HTML_FILE = "index.html"


def get_nse_session():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json,text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.nseindia.com/",
    }
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=headers, timeout=10)
    return session, headers


def get_nifty500_symbols():
    """Fetches official Nifty 500 tickers from NSE."""
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    try:
        session, headers = get_nse_session()
        resp = session.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        return [f"{sym.strip()}.NS" for sym in df["Symbol"].dropna().unique()]
    except Exception as e:
        print(f"Error fetching Nifty 500 list: {e}")
        return []


def get_nse_holidays(year):
    """Fetches NSE equity trading holidays for the given year."""
    url = "https://www.nseindia.com/api/holiday-master?type=trading"
    try:
        session, headers = get_nse_session()
        resp = session.get(url, headers=headers, timeout=10)
        data = resp.json()
        holidays = set()
        for item in data.get("CM", []):
            dt = datetime.strptime(item["tradingDate"], "%d-%b-%Y").date()
            if dt.year == year:
                holidays.add(dt)
        return holidays
    except Exception as e:
        print(f"Warning: Could not fetch NSE holiday list ({e}). Falling back to Mon-Fri.")
        return set()


def is_last_trading_day_of_month(check_date):
    """Checks if check_date is the final NSE trading session of its month."""
    holidays = get_nse_holidays(check_date.year)
    last_cal_day = calendar.monthrange(check_date.year, check_date.month)[1]
    d = date(check_date.year, check_date.month, last_cal_day)

    while d.weekday() >= 5 or d in holidays:
        d -= timedelta(days=1)

    return check_date == d, d


def get_month_strings(now_ist, mode):
    """
    Returns (source_ym, target_ym_label):
    - In 'hourly' mode: uses previous month OHLC for current month trading.
    - In 'monthend' mode: uses current month OHLC for next month's watchlist.
    """
    y, m = now_ist.year, now_ist.month
    if mode == "hourly":
        src_y, src_m = (y - 1, 12) if m == 1 else (y, m - 1)
        tgt_date = date(y, m, 1)
    else:
        src_y, src_m = y, m
        nxt_y, nxt_m = (y + 1, 1) if m == 12 else (y, m + 1)
        tgt_date = date(nxt_y, nxt_m, 1)

    return f"{src_y:04d}-{src_m:02d}", tgt_date.strftime("%B %Y")


def compute_monthly_pivots(symbols, source_ym):
    """Calculates Narrow Monthly CPR & Camarilla R3 using source_ym monthly OHLC."""
    print(f"Downloading monthly data for {len(symbols)} stocks (Source Month: {source_ym})...")
    monthly_df = yf.download(
        symbols,
        period="3mo",
        interval="1mo",
        group_by="ticker",
        progress=False,
        threads=True,
    )

    narrow_cpr_stocks = {}

    for sym in symbols:
        try:
            df = monthly_df[sym].dropna()
            src_data = df[df.index.strftime("%Y-%m") == source_ym]
            if src_data.empty:
                continue

            high = float(src_data["High"].iloc[0])
            low = float(src_data["Low"].iloc[0])
            close = float(src_data["Close"].iloc[0])

            pivot = (high + low + close) / 3.0
            bc = (high + low) / 2.0
            tc = (2.0 * pivot) - bc
            cpr_width_pct = (abs(tc - bc) / pivot) * 100.0

            if cpr_width_pct < CPR_WIDTH_THRESHOLD:
                cam_r3 = close + ((high - low) * 1.1 / 4.0)
                narrow_cpr_stocks[sym] = {
                    "symbol": sym.replace(".NS", ""),
                    "close": round(close, 2),
                    "pivot": round(pivot, 2),
                    "cpr_width": round(cpr_width_pct, 3),
                    "bc": round(min(bc, tc), 2),
                    "tc": round(max(bc, tc), 2),
                    "cam_r3": round(cam_r3, 2),
                }
        except Exception:
            continue

    sorted_candidates = dict(
        sorted(narrow_cpr_stocks.items(), key=lambda item: item[1]["cpr_width"])
    )
    print(f"Found {len(sorted_candidates)} Narrow Monthly CPR stocks (<{CPR_WIDTH_THRESHOLD}%).")
    return sorted_candidates


def check_hourly_camarilla_breakouts(candidates, now_ist):
    """Checks if the latest completed 1H candle crossed & closed above Camarilla R3."""
    if not candidates:
        return []

    tickers = list(candidates.keys())
    hourly_df = yf.download(
        tickers,
        period="5d",
        interval="60m",
        group_by="ticker",
        progress=False,
        threads=True,
    )

    breakouts = []
    for sym, meta in candidates.items():
        try:
            df = hourly_df[sym].dropna() if len(tickers) > 1 else hourly_df.dropna()
            if df.empty or len(df) < 2:
                continue

            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC").tz_convert(IST)
            else:
                df.index = df.index.tz_convert(IST)

            completed_bars = []
            for ts, row in df.iterrows():
                bar_end = ts + pd.Timedelta(hours=1)
                if ts.hour == 14 and ts.minute == 15:
                    bar_end = ts.replace(hour=15, minute=30)
                if now_ist >= bar_end:
                    completed_bars.append((ts, bar_end, row))

            if len(completed_bars) < 2:
                continue

            prev_ts, _, prev_row = completed_bars[-2]
            curr_ts, curr_end, curr_row = completed_bars[-1]

            if curr_ts.date() != now_ist.date():
                continue

            prev_close = float(prev_row["Close"])
            curr_close = float(curr_row["Close"])
            r3 = meta["cam_r3"]

            if prev_close <= r3 and curr_close > r3:
                breakouts.append({
                    **meta,
                    "date": curr_ts.strftime("%d %b %Y"),
                    "candle_time": f"{curr_ts.strftime('%H:%M')}-{curr_end.strftime('%H:%M')}",
                    "curr_close": round(curr_close, 2),
                    "pct_above_r3": round(((curr_close - r3) / r3) * 100.0, 2),
                })
        except Exception:
            continue

    return sorted(breakouts, key=lambda x: x["cpr_width"])


def send_telegram_messages(messages):
    """Sends one or more Markdown messages safely under Telegram's 4096-char limit."""
    for msg in messages:
        print(msg)
        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": "Markdown",
                "disable_web_page_preview": True,
            }
            requests.post(url, json=payload, timeout=10)


def format_monthend_watchlist(candidates, target_label, now_ist):
    """Formats the complete month-end Narrow CPR watchlist, chunking if > 35 stocks."""
    now_str = now_ist.strftime("%d %b %Y, %H:%M IST")
    items = list(candidates.values())

    if not items:
        return [f"📅 *{target_label} Narrow Monthly CPR Watchlist*\nNo Nifty 500 stocks formed a CPR < {CPR_WIDTH_THRESHOLD}%."]

    header = (
        f"📅 *{target_label} Narrow Monthly CPR Watchlist*\n"
        f"🕒 Generated: `{now_str}` (EOD)\n"
        f"📊 Total Stocks (<{CPR_WIDTH_THRESHOLD}% CPR): `{len(items)}`\n"
        f"_Sorted tightest CPR first:_\n"
    )

    chunks = []
    current_lines = [header]

    for idx, s in enumerate(items, start=1):
        tv_url = f"https://www.tradingview.com/chart/?symbol=NSE:{s['symbol']}"
        entry = (
            f"{idx}. *[{s['symbol']}]({tv_url})* | Width: `{s['cpr_width']}%` | Close: `₹{s['close']}`\n"
            f"   └ CPR: `₹{s['bc']}–₹{s['tc']}` | Cam R3: `₹{s['cam_r3']}`"
        )
        if len("\n".join(current_lines + [entry])) > 3800:
            chunks.append("\n".join(current_lines))
            current_lines = [f"📅 *{target_label} Narrow CPR Watchlist (Cont.)*\n", entry]
        else:
            current_lines.append(entry)

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def format_hourly_alert(breakouts, narrow_count, target_label, now_ist):
    now_str = now_ist.strftime("%d %b %Y, %H:%M IST")
    if not breakouts:
        print(f"[{now_str}] No new 1H Camarilla R3 breakouts for {target_label}.")
        return []

    lines = [
        f"🚨 *{target_label} Narrow CPR + 1H Camarilla R3 Breakout*",
        f"🕒 Check Time: `{now_str}`",
        f"📊 Monitored Universe: `{narrow_count}` Narrow CPR stocks\n",
    ]

    for b in breakouts:
        tv_url = f"https://www.tradingview.com/chart/?symbol=NSE:{b['symbol']}"
        lines.append(
            f"• *[{b['symbol']}]({tv_url})* | Close: `₹{b['curr_close']}` (+{b['pct_above_r3']}% above R3)\n"
            f"  └ Cam R3: `₹{b['cam_r3']}` | CPR Width: `{b['cpr_width']}%` | Bar: `{b['candle_time']}`"
        )
    return ["\n".join(lines)]


def load_dashboard_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "active_month": "",
        "active_watchlist": [],
        "next_month": "",
        "next_watchlist": [],
        "hourly_breakouts": [],
        "last_updated": "",
    }


def save_dashboard_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def build_html_dashboard(state, now_ist):
    """Generates a responsive dark-mode GitHub Pages HTML dashboard."""
    now_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")
    active_month = state.get("active_month") or now_ist.strftime("%B %Y")
    active_list = state.get("active_watchlist", [])
    next_month = state.get("next_month") or "Upcoming Month"
    next_list = state.get("next_watchlist", [])
    breakouts = state.get("hourly_breakouts", [])

    # Decide default active tab
    default_tab = "breakouts" if breakouts else ("next" if next_list and not active_list else "active")

    def render_watchlist_rows(items):
        if not items:
            return '<tr><td colspan="7" class="empty-msg">No stocks loaded for this list yet. Run the scanner or wait for month-end EOD.</td></tr>'
        rows = []
        for idx, s in enumerate(items, start=1):
            tv_url = f"https://www.tradingview.com/chart/?symbol=NSE:{s['symbol']}"
            badge_cls = "badge-ultra" if s["cpr_width"] < 0.20 else "badge-narrow"
            rows.append(f"""
            <tr>
                <td class="num">{idx}</td>
                <td><a href="{tv_url}" target="_blank" rel="noopener" class="sym-link">{s['symbol']} ↗</a></td>
                <td class="num"><span class="badge {badge_cls}">{s['cpr_width']:.3f}%</span></td>
                <td class="num">₹{s['close']:,.2f}</td>
                <td class="num">₹{s['bc']:,.2f} – ₹{s['tc']:,.2f}</td>
                <td class="num r3-val">₹{s['cam_r3']:,.2f}</td>
                <td class="num">+{((s['cam_r3'] - s['close']) / s['close'] * 100):.2f}%</td>
            </tr>
            """)
        return "".join(rows)

    def render_breakout_rows(items):
        if not items:
            return '<tr><td colspan="7" class="empty-msg">No 1H Camarilla R3 breakouts triggered yet. Alerts populate automatically at 10:15–15:15 IST.</td></tr>'
        rows = []
        for b in items:
            tv_url = f"https://www.tradingview.com/chart/?symbol=NSE:{b['symbol']}"
            rows.append(f"""
            <tr>
                <td><span class="time-pill">{b.get('date', '')} • {b['candle_time']}</span></td>
                <td><a href="{tv_url}" target="_blank" rel="noopener" class="sym-link">{b['symbol']} ↗</a></td>
                <td class="num"><span class="badge badge-narrow">{b['cpr_width']:.3f}%</span></td>
                <td class="num">₹{b['cam_r3']:,.2f}</td>
                <td class="num break-val">₹{b['curr_close']:,.2f}</td>
                <td class="num pos">+{b['pct_above_r3']:.2f}%</td>
                <td class="num">₹{b['bc']:,.2f} – ₹{b['tc']:,.2f}</td>
            </tr>
            """)
        return "".join(rows)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NSE Narrow Monthly CPR & 1H Camarilla R3 Scanner</title>
    <style>
        :root {{
            --bg: #0b0f19;
            --card: #111827;
            --card-hover: #1f2937;
            --border: #1e293b;
            --text: #f1f5f9;
            --muted: #94a3b8;
            --accent: #38bdf8;
            --green: #10b981;
            --amber: #f59e0b;
            --purple: #a78bfa;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.5;
            padding: 20px;
        }}
        .container {{ max-width: 1180px; margin: 0 auto; }}
        header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border);
            margin-bottom: 24px;
        }}
        h1 {{ font-size: 1.5rem; font-weight: 700; color: #fff; }}
        .subtitle {{ font-size: 0.88rem; color: var(--muted); margin-top: 4px; }}
        .timestamp {{
            background: var(--card);
            border: 1px solid var(--border);
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 0.82rem;
            color: var(--accent);
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .stat-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
        }}
        .stat-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
        .stat-value {{ font-size: 1.65rem; font-weight: 700; margin-top: 6px; color: #fff; }}
        .stat-sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}
        .controls {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 16px;
        }}
        .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; }}
        .tab-btn {{
            background: var(--card);
            color: var(--muted);
            border: 1px solid var(--border);
            padding: 9px 16px;
            border-radius: 8px;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s;
        }}
        .tab-btn:hover {{ background: var(--card-hover); color: #fff; }}
        .tab-btn.active {{
            background: var(--accent);
            color: #0b0f19;
            border-color: var(--accent);
        }}
        .search-box {{
            background: var(--card);
            border: 1px solid var(--border);
            color: #fff;
            padding: 9px 14px;
            border-radius: 8px;
            font-size: 0.88rem;
            min-width: 220px;
        }}
        .search-box:focus {{ outline: none; border-color: var(--accent); }}
        .table-wrap {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow-x: auto;
        }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
        th {{
            text-align: left;
            padding: 13px 16px;
            background: rgba(255,255,255,0.02);
            color: var(--muted);
            font-weight: 600;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid var(--border);
            white-space: nowrap;
        }}
        td {{
            padding: 12px 16px;
            border-bottom: 1px solid var(--border);
            white-space: nowrap;
        }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background: rgba(255,255,255,0.02); }}
        th.num, td.num {{ text-align: right; }}
        .sym-link {{
            color: var(--accent);
            text-decoration: none;
            font-weight: 700;
        }}
        .sym-link:hover {{ text-decoration: underline; }}
        .badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .badge-ultra {{ background: rgba(16, 185, 129, 0.16); color: var(--green); }}
        .badge-narrow {{ background: rgba(56, 189, 248, 0.15); color: var(--accent); }}
        .r3-val {{ color: var(--amber); font-weight: 600; }}
        .break-val {{ color: var(--green); font-weight: 700; }}
        .pos {{ color: var(--green); font-weight: 600; }}
        .time-pill {{
            background: rgba(167, 139, 250, 0.15);
            color: var(--purple);
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .empty-msg {{
            text-align: center;
            color: var(--muted);
            padding: 36px 16px;
            white-space: normal;
        }}
        .tab-panel {{ display: none; }}
        .tab-panel.active {{ display: block; }}
        footer {{
            margin-top: 24px;
            text-align: center;
            font-size: 0.78rem;
            color: var(--muted);
        }}
    </style>
</head>
<body>
<div class="container">
    <header>
        <div>
            <h1>NSE Narrow Monthly CPR &amp; 1H Camarilla R3 Scanner</h1>
            <div class="subtitle">Nifty 500 Universe • Narrow CPR (&lt; {CPR_WIDTH_THRESHOLD:.2f}%) • 1H Camarilla R3 Breakout Engine</div>
        </div>
        <div class="timestamp">Last Updated: {now_str}</div>
    </header>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-label">1H Camarilla R3 Breakouts</div>
            <div class="stat-value" style="color: var(--green);">{len(breakouts)}</div>
            <div class="stat-sub">Completed 1H closes above Monthly R3</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">{active_month} Narrow CPR</div>
            <div class="stat-value" style="color: var(--accent);">{len(active_list)}</div>
            <div class="stat-sub">Active intraday breakout watchlist</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">{next_month} Watchlist</div>
            <div class="stat-value" style="color: var(--amber);">{len(next_list)}</div>
            <div class="stat-sub">Updated at month-end EOD</div>
        </div>
    </div>

    <div class="controls">
        <div class="tabs">
            <button class="tab-btn {'active' if default_tab == 'breakouts' else ''}" onclick="switchTab('breakouts', this)">
                1H Camarilla R3 Breakouts ({len(breakouts)})
            </button>
            <button class="tab-btn {'active' if default_tab == 'active' else ''}" onclick="switchTab('active', this)">
                {active_month} Narrow CPR ({len(active_list)})
            </button>
            <button class="tab-btn {'active' if default_tab == 'next' else ''}" onclick="switchTab('next', this)">
                {next_month} Watchlist ({len(next_list)})
            </button>
        </div>
        <input type="text" id="symbolSearch" class="search-box" placeholder="Filter symbol (e.g. RELIANCE)..." onkeyup="filterTables()">
    </div>

    <div id="panel-breakouts" class="tab-panel {'active' if default_tab == 'breakouts' else ''}">
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>Breakout Candle (IST)</th>
                        <th>Symbol</th>
                        <th class="num">CPR Width</th>
                        <th class="num">Monthly Cam R3</th>
                        <th class="num">1H Close</th>
                        <th class="num">% Above R3</th>
                        <th class="num">Monthly CPR (BC–TC)</th>
                    </tr>
                </thead>
                <tbody>
                    {render_breakout_rows(breakouts)}
                </tbody>
            </table>
        </div>
    </div>

    <div id="panel-active" class="tab-panel {'active' if default_tab == 'active' else ''}">
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th class="num">#</th>
                        <th>Symbol</th>
                        <th class="num">CPR Width</th>
                        <th class="num">Prev Month Close</th>
                        <th class="num">Monthly CPR (BC–TC)</th>
                        <th class="num">Monthly Cam R3</th>
                        <th class="num">Dist. to R3</th>
                    </tr>
                </thead>
                <tbody>
                    {render_watchlist_rows(active_list)}
                </tbody>
            </table>
        </div>
    </div>

    <div id="panel-next" class="tab-panel {'active' if default_tab == 'next' else ''}">
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th class="num">#</th>
                        <th>Symbol</th>
                        <th class="num">CPR Width</th>
                        <th class="num">Month-End Close</th>
                        <th class="num">Next Month CPR (BC–TC)</th>
                        <th class="num">Next Month Cam R3</th>
                        <th class="num">Dist. to R3</th>
                    </tr>
                </thead>
                <tbody>
                    {render_watchlist_rows(next_list)}
                </tbody>
            </table>
        </div>
    </div>

    <footer>
        Click any symbol to open its live TradingView NSE chart. Automatically updated via GitHub Actions.
    </footer>
</div>

<script>
function switchTab(tabId, btn) {{
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.getElementById('panel-' + tabId).classList.add('active');
    btn.classList.add('active');
}}

function filterTables() {{
    const q = document.getElementById('symbolSearch').value.toUpperCase();
    document.querySelectorAll('tbody tr').forEach(row => {{
        if (row.querySelector('.empty-msg')) return;
        row.style.display = row.textContent.toUpperCase().includes(q) ? '' : 'none';
    }});
}}
</script>
</body>
</html>
"""
    with open(HTML_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated {HTML_FILE} successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hourly", "monthend"], default="hourly")
    parser.add_argument("--force", action="store_true", help="Bypass last-trading-day check for manual testing")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    today_ist = now_ist.date()

    if args.mode == "monthend" and not args.force:
        is_last, last_td = is_last_trading_day_of_month(today_ist)
        if not is_last:
            print(f"Today ({today_ist}) is not the last trading day of the month (Last trading day: {last_td}). Exiting.")
            sys.exit(0)

    source_ym, target_label = get_month_strings(now_ist, args.mode)
    symbols = get_nifty500_symbols()
    candidates = compute_monthly_pivots(symbols, source_ym)

    state = load_dashboard_state()
    state["last_updated"] = now_ist.strftime("%Y-%m-%d %H:%M IST")

    if args.mode == "monthend":
        state["next_month"] = target_label
        state["next_watchlist"] = list(candidates.values())
        save_dashboard_state(state)
        build_html_dashboard(state, now_ist)

        msgs = format_monthend_watchlist(candidates, target_label, now_ist)
        send_telegram_messages(msgs)
    else:
        state["active_month"] = target_label
        state["active_watchlist"] = list(candidates.values())
        breakouts = check_hourly_camarilla_breakouts(candidates, now_ist)

        # Keep existing breakouts for the same active month & append any new ones
        existing = [
            b for b in state.get("hourly_breakouts", [])
            if b.get("month") == target_label
        ]
        seen_keys = {(b["symbol"], b["date"], b["candle_time"]) for b in existing}
        for b in breakouts:
            b["month"] = target_label
            key = (b["symbol"], b["date"], b["candle_time"])
            if key not in seen_keys:
                existing.insert(0, b)
                seen_keys.add(key)

        state["hourly_breakouts"] = existing
        save_dashboard_state(state)
        build_html_dashboard(state, now_ist)

        msgs = format_hourly_alert(breakouts, len(candidates), target_label, now_ist)
        send_telegram_messages(msgs)
