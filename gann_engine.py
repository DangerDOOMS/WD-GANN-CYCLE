import os
import math
import datetime as dt
import requests
import pandas as pd
import numpy as np
import yfinance as yf

TG_TOKEN = os.environ.get("TG_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

STOCKS_UNIVERSE = [
    ("HDFCBANK", "Banking & Finance"), ("ICICIBANK", "Banking & Finance"), ("SBIN", "Banking & Finance"),
    ("AXISBANK", "Banking & Finance"), ("KOTAKBANK", "Banking & Finance"), ("INDUSINDBK", "Banking & Finance"),
    ("BANKBARODA", "Banking & Finance"), ("PNB", "Banking & Finance"), ("CANBK", "Banking & Finance"),
    ("IDFCFIRSTB", "Banking & Finance"), ("FEDERALBNK", "Banking & Finance"), ("AUBANK", "Banking & Finance"),
    ("BANDHANBNK", "Banking & Finance"), ("RBLBANK", "Banking & Finance"), ("BAJFINANCE", "Banking & Finance"),
    ("BAJAJFINSV", "Banking & Finance"), ("CHOLAFIN", "Banking & Finance"), ("SHRIRAMFIN", "Banking & Finance"),
    ("SBILIFE", "Banking & Finance"), ("HDFCLIFE", "Banking & Finance"),
    ("TCS", "IT & Tech"), ("INFY", "IT & Tech"), ("WIPRO", "IT & Tech"), ("HCLTECH", "IT & Tech"),
    ("TECHM", "IT & Tech"), ("LTIM", "IT & Tech"), ("PERSISTENT", "IT & Tech"), ("COFORGE", "IT & Tech"),
    ("MPHASIS", "IT & Tech"), ("OFSS", "IT & Tech"), ("TATAELXSI", "IT & Tech"), ("KPITTECH", "IT & Tech"),
    ("RELIANCE", "Energy & Power"), ("ONGC", "Energy & Power"), ("BPCL", "Energy & Power"), ("IOC", "Energy & Power"),
    ("GAIL", "Energy & Power"), ("NTPC", "Energy & Power"), ("POWERGRID", "Energy & Power"), ("COALINDIA", "Energy & Power"),
    ("TATAPOWER", "Energy & Power"), ("ADANIGREEN", "Energy & Power"), ("ADANIPORTS", "Energy & Power"), ("PETRONET", "Energy & Power"),
    ("TMPV", "Auto & Mobility"), ("M&M", "Auto & Mobility"), ("MARUTI", "Auto & Mobility"), ("BAJAJ-AUTO", "Auto & Mobility"),
    ("EICHERMOT", "Auto & Mobility"), ("HEROMOTOCO", "Auto & Mobility"), ("TVSMOTOR", "Auto & Mobility"), ("ASHOKLEY", "Auto & Mobility"),
    ("MOTHERSON", "Auto & Mobility"), ("BALKRISIND", "Auto & Mobility"), ("BHARATFORG", "Auto & Mobility"), ("EXIDEIND", "Auto & Mobility"),
    ("SUNPHARMA", "Pharma & Healthcare"), ("CIPLA", "Pharma & Healthcare"), ("DRREDDY", "Pharma & Healthcare"), ("DIVISLAB", "Pharma & Healthcare"),
    ("LUPIN", "Pharma & Healthcare"), ("AUROPHARMA", "Pharma & Healthcare"), ("TORNTPHARM", "Pharma & Healthcare"), ("ALKEM", "Pharma & Healthcare"),
    ("BIOCON", "Pharma & Healthcare"), ("LAURUSLABS", "Pharma & Healthcare"), ("APOLLOHOSP", "Pharma & Healthcare"), ("MAXHEALTH", "Pharma & Healthcare"),
    ("TATASTEEL", "Metals & Mining"), ("HINDALCO", "Metals & Mining"), ("JSWSTEEL", "Metals & Mining"), ("VEDL", "Metals & Mining"),
    ("JINDALSTEL", "Metals & Mining"), ("NMDC", "Metals & Mining"), ("SAIL", "Metals & Mining"), ("NATIONALUM", "Metals & Mining"),
    ("HINDCOPPER", "Metals & Mining"), ("APLAPOLLO", "Metals & Mining"),
    ("ITC", "FMCG & Consumer"), ("HINDUNILVR", "FMCG & Consumer"), ("NESTLEIND", "FMCG & Consumer"), ("BRITANNIA", "FMCG & Consumer"),
    ("DABUR", "FMCG & Consumer"), ("MARICO", "FMCG & Consumer"), ("GODREJCP", "FMCG & Consumer"), ("COLPAL", "FMCG & Consumer"),
    ("TATACONSUM", "FMCG & Consumer"), ("ETERNAL", "FMCG & Consumer"), ("TITAN", "FMCG & Consumer"), ("TRENT", "FMCG & Consumer"),
    ("BHARTIARTL", "Telecom & Infra"), ("LT", "Telecom & Infra"), ("ULTRACEMCO", "Telecom & Infra"), ("GRASIM", "Telecom & Infra"),
    ("AMBUJACEM", "Telecom & Infra"), ("ACC", "Telecom & Infra"), ("SIEMENS", "Telecom & Infra"), ("ABB", "Telecom & Infra"),
    ("HAVELLS", "Telecom & Infra"), ("INDUSTOWER", "Telecom & Infra")
]

SECTOR_INDICES = {
    "Banking & Finance": "^NSEBANK", "IT & Tech": "^CNXIT", "Energy & Power": "^CNXENERGY",
    "Auto & Mobility": "^CNXAUTO", "Pharma & Healthcare": "^CNXPHARMA", "Metals & Mining": "^CNXMETAL",
    "FMCG & Consumer": "^CNXFMCG", "Telecom & Infra": "^CNXINFRA"
}
TICKER_ALIAS = {"TMPV": "TATAMOTORS.NS", "ETERNAL": "ETERNAL.NS"}
GANN_CYCLES = [45, 60, 90, 120, 144, 180, 270, 360]
FIBO_CYCLES = [89, 144]

def next_trading_day(d):
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d

def check_astro(d):
    if (d.month == 3 and abs(d.day - 21) <= 2) or (d.month == 6 and abs(d.day - 21) <= 2) or \
       (d.month == 9 and abs(d.day - 23) <= 2) or (d.month == 12 and abs(d.day - 22) <= 2):
        return "SOLSTICE/EQUINOX"
    if d.day in [6, 7, 21, 22]:
        return "Monthly Gann Date"
    return ""

def calc_sq9(p):
    r = math.sqrt(p)
    return {
        "res45": round((r + 0.25) ** 2, 2), "res90": round((r + 0.50) ** 2, 2),
        "res135": round((r + 0.75) ** 2, 2), "res180": round((r + 1.00) ** 2, 2),
        "res270": round((r + 1.50) ** 2, 2), "res360": round((r + 2.00) ** 2, 2),
        "sup45": round((max(0.1, r - 0.25)) ** 2, 2), "sup90": round((max(0.1, r - 0.50)) ** 2, 2),
        "sup135": round((max(0.1, r - 0.75)) ** 2, 2), "sup180": round((max(0.1, r - 1.00)) ** 2, 2),
        "sup270": round((max(0.1, r - 1.50)) ** 2, 2), "sup360": round((max(0.1, r - 2.00)) ** 2, 2)
    }

def analyze_df(name, sector, df, lookback, tf, sec_bias):
    df = df.dropna(subset=["Close", "High", "Low"]).copy()
    if len(df) < 30:
        return None
    last_dt = df.index[-1].date()
    prev_c = float(df["Close"].iloc[-2])
    cmp = round(float(df["Close"].iloc[-1]), 2)

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = round(float(100 - (100 / (1 + rs.iloc[-1]))), 1) if not np.isnan(rs.iloc[-1]) else 50.0
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    atr = round(float(tr.rolling(14).mean().iloc[-1]), 2)
    avg_v = df["Volume"].iloc[-11:-1].mean()
    rvol = round(float(df["Volume"].iloc[-1] / avg_v), 2) if avg_v and avg_v > 0 else 1.0

    sub = df.iloc[-lookback:]
    max_i, min_i = sub["High"].idxmax(), sub["Low"].idxmin()
    is_low = min_i >= max_i
    base_dt = min_i.date() if is_low else max_i.date()
    base_p = round(float(sub.loc[min_i, "Low"] if is_low else sub.loc[max_i, "High"]), 2)
    bars = max(1, len(df.loc[min_i if is_low else max_i:]) - 1)
    days_passed = max(0, (last_dt - base_dt).days)

    next_name, next_dt_str, d_left = "360d+", "-", 999
    is_alert, reasons, score = False, [], 0
    for m in sorted(list(set(GANN_CYCLES + FIBO_CYCLES))):
        tdt = next_trading_day(base_dt + dt.timedelta(days=m))
        if days_passed <= m:
            rem = (tdt - last_dt).days
            tag = "144 MASTER" if m == 144 else ("89 FIBO" if m == 89 else f"{m}d Gann")
            if rem < d_left:
                d_left, next_name, next_dt_str = rem, tag, tdt.strftime("%Y-%m-%d")
            if 0 <= rem <= 2:
                is_alert = True
                if m == 144:
                    reasons.append("144 GANN-FIBO MASTER")
                    score += 5
                elif m == 89:
                    reasons.append("89 FIBO MAJOR")
                    score += 3
                else:
                    reasons.append(f"{m}d Gann")
                    score += 3

    is_pts = (abs(abs(cmp - base_p) - bars) <= max(1.0, cmp * 0.004)) or (abs(abs((cmp - base_p) / base_p) * 100 - (bars / 10.0)) <= 0.25)
    if is_pts:
        reasons.append("PRICE-TIME SQUARED")
        score += 4
    astro = check_astro(last_dt + dt.timedelta(days=1))
    if astro:
        reasons.append(astro)
        score += 3
    if (is_low and "BULLISH" in sec_bias) or ((not is_low) and "BEARISH" in sec_bias):
        reasons.append("SECTOR MATCH")
        score += 2
    if rvol >= 1.5:
        score += 2

    sq9, psq9 = calc_sq9(cmp), calc_sq9(prev_c)
    act_msg = ""
    if cmp > psq9["res45"] and prev_c <= psq9["res45"]:
        act_msg = f"BULLISH 45° BREAKOUT (> Rs.{psq9['res45']})"
    elif cmp < psq9["sup45"] and prev_c >= psq9["sup45"]:
        act_msg = f"BEARISH 45° BREAKDOWN (< Rs.{psq9['sup45']})"

    return {
        "name": name, "sector": sector, "tf": tf, "cmp": cmp, "is_low": is_low,
        "next_cycle": next_name, "next_date": next_dt_str, "days_left": d_left,
        "rsi": rsi, "atr": atr, "rvol": rvol, "sq9": sq9,
        "is_alert": is_alert, "is_pts": is_pts, "act_msg": act_msg,
        "reasons": " + ".join(reasons), "score": score
    }

def main():
    sec_biases = {}
    for sname, ssym in SECTOR_INDICES.items():
        try:
            sdf = yf.download(ssym, period="1y", interval="1d", progress=False, auto_adjust=False)
            if isinstance(sdf.columns, pd.MultiIndex):
                sdf.columns = sdf.columns.get_level_values(0)
            r = analyze_df(sname, sname, sdf, 45, "DAILY", "")
            sec_biases[sname] = "BULLISH" if (r and r["is_low"]) else "BEARISH"
        except Exception:
            sec_biases[sname] = "NEUTRAL"

    tickers = [TICKER_ALIAS.get(s, f"{s}.NS") for s, _ in STOCKS_UNIVERSE]
    raw = yf.download(tickers, period="5y", interval="1d", group_by="ticker", progress=False, auto_adjust=False, threads=True)

    activated, calls, puts = [], [], []
    synced = 0
    for stk, sec in STOCKS_UNIVERSE:
        tkr = TICKER_ALIAS.get(stk, f"{stk}.NS")
        try:
            df_d = raw[tkr].dropna(subset=["Close"])
            if len(df_d) < 40:
                continue
            synced += 1
            sb = sec_biases.get(sec, "NEUTRAL")
            rd = analyze_df(stk, sec, df_d, 90, "DAILY", sb)
            df_w = df_d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            rw = analyze_df(stk, sec, df_w, 65, "WEEKLY", sb)
            df_m = df_d.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            rm = analyze_df(stk, sec, df_m, 48, "MONTHLY", sb)

            for r in [rd, rw, rm]:
                if not r:
                    continue
                if r["act_msg"]:
                    activated.append(r)
                if r["is_alert"] or r["is_pts"]:
                    if r["is_low"]:
                        calls.append(r)
                    else:
                        puts.append(r)
        except Exception:
            continue

    calls.sort(key=lambda x: x["score"], reverse=True)
    puts.sort(key=lambda x: x["score"], reverse=True)

    today_str = dt.date.today().strftime("%d-%b-%Y")
    msg = f"*W.D. GANN CYCLE — AUTO REPORT ({today_str})*\nSynced: {synced}/100 Stocks (Daily + Weekly + Monthly)\n\n"
    msg += "*PART 1: NEXT-DAY CONFIRMATION (T+1 Signal Activated):*\n"
    if not activated:
        msg += "- Aaj koi naya 45° breakout/breakdown activate nahi hua.\n"
    for x in activated[:5]:
        msg += f"- *{x['name']}* [{x['tf']}] @ Rs.{x['cmp']} -> *{x['act_msg']}*\n"

    msg += "\n*PART 2: CALL SIDE / BULLISH (Top 5 Ranked):*\n"
    for i, x in enumerate(calls[:5], 1):
        sq = x["sq9"]
        msg += f"*{i}. {x['name']}* [{x['tf']}] ({x['sector']}) | CMP: Rs.{x['cmp']}\n   Next: *{x['next_cycle']}* on *{x['next_date']}* ({x['days_left']}d)\n   Reason: {x['reasons']} | RVOL:{x['rvol']}x | RSI:{x['rsi']} | ATR:Rs.{x['atr']}\n   *Buy > Rs.{sq['res45']}* | 90°:Rs.{sq['res90']} | 180°:Rs.{sq['res180']} | 360°:Rs.{sq['res360']} | SL:Rs.{sq['sup45']}\n"

    msg += "\n*PART 3: PUT SIDE / BEARISH (Top 5 Ranked):*\n"
    for i, x in enumerate(puts[:5], 1):
        sq = x["sq9"]
        msg += f"*{i}. {x['name']}* [{x['tf']}] ({x['sector']}) | CMP: Rs.{x['cmp']}\n   Next: *{x['next_cycle']}* on *{x['next_date']}* ({x['days_left']}d)\n   Reason: {x['reasons']} | RVOL:{x['rvol']}x | RSI:{x['rsi']} | ATR:Rs.{x['atr']}\n   *Sell < Rs.{sq['sup45']}* | 90°:Rs.{sq['sup90']} | 180°:Rs.{sq['sup180']} | 360°:Rs.{sq['sup360']} | SL:Rs.{sq['res45']}\n"

    if TG_TOKEN and TG_CHAT_ID:
        for i in range(0, len(msg), 3900):
            requests.post(
                f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": msg[i:i+3900], "parse_mode": "Markdown"},
                timeout=20
            )

if __name__ == "__main__":
    main()
