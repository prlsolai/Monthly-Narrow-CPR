import os
import io
import sys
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

    if args.mode == "monthend":
        msgs = format_monthend_watchlist(candidates, target_label, now_ist)
        send_telegram_messages(msgs)
    else:
        breakouts = check_hourly_camarilla_breakouts(candidates, now_ist)
        msgs = format_hourly_alert(breakouts, len(candidates), target_label, now_ist)
        send_telegram_messages(msgs)
