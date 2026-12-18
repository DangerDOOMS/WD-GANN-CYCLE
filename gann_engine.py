import os
import json
import math
import datetime as dt
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
TICKER_ALIAS = {"TMPV": "TATAMOTORS.NS", "ETERNAL": "ZOMATO.NS"}
FALLBACK_ALIAS = {"TATAMOTORS.NS": "TMPV.NS", "ZOMATO.NS": "ETERNAL.NS"}
ALL_CYCLES = [30, 45, 60, 89, 90, 120, 144, 180, 270, 360]

def next_trading_day(d):
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d

def check_solstice(d):
    if (d.month == 3 and abs(d.day - 21) <= 2) or (d.month == 6 and abs(d.day - 21) <= 2) or \
       (d.month == 9 and abs(d.day - 23) <= 2) or (d.month == 12 and abs(d.day - 22) <= 2):
        return True
    return False

def calc_sq9(p):
    r = math.sqrt(p)
    return {
        "res_45": round((r + 0.25) ** 2, 2), "res_90": round((r + 0.50) ** 2, 2),
        "res_135": round((r + 0.75) ** 2, 2), "res_180": round((r + 1.00) ** 2, 2),
        "res_270": round((r + 1.50) ** 2, 2), "res_360": round((r + 2.00) ** 2, 2),
        "sup_45": round((max(0.1, r - 0.25)) ** 2, 2), "sup_90": round((max(0.1, r - 0.50)) ** 2, 2),
        "sup_135": round((max(0.1, r - 0.75)) ** 2, 2), "sup_180": round((max(0.1, r - 1.00)) ** 2, 2),
        "sup_270": round((max(0.1, r - 1.50)) ** 2, 2), "sup_360": round((max(0.1, r - 2.00)) ** 2, 2)
    }

def analyze_df(name, sector, df, lookback, tf, sec_bias):
    df = df.dropna(subset=["Close", "High", "Low"]).copy()
    if len(df) < 12:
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
    atr = round(float(tr.rolling(14).mean().iloc[-1]), 2) if len(df) >= 14 else round(float(tr.mean()), 2)
    avg_v = df["Volume"].iloc[-11:-1].mean()
    rvol = round(float(df["Volume"].iloc[-1] / avg_v), 2) if avg_v and avg_v > 0 else 1.0

    sub = df.iloc[-lookback:]
    max_i, min_i = sub["High"].idxmax(), sub["Low"].idxmin()
    is_low = min_i >= max_i
    base_idx = min_i if is_low else max_i
    base_dt = base_idx.date()
    base_p = round(float(sub.loc[min_i, "Low"] if is_low else sub.loc[max_i, "High"]), 2)
    bars = max(1, len(df.loc[base_idx:]) - 1)
    days_passed = max(0, (last_dt - base_dt).days)

    next_name, next_dt_str, d_left = "360d+", "-", 999
    is_alert, reasons, score = False, [], 0
    cycles_map = {}

    for m in ALL_CYCLES:
        tdt = next_trading_day(base_dt + dt.timedelta(days=m))
        dt_str = tdt.strftime("%Y-%m-%d")
        if days_passed > m:
            idx_pos = min(len(df) - 1, df.index.get_loc(base_idx) + max(1, round(m * 0.7)))
            c_val = round(float(df["Close"].iloc[idx_pos]), 2)
            pct = round(((c_val - base_p) / base_p) * 100, 1)
            cycles_map[f"{m}d"] = f"DONE ({dt_str} | ₹{c_val} | {pct:+}%)"
        else:
            cycles_map[f"{m}d"] = dt_str
            rem = (tdt - last_dt).days
            tag = "144 MASTER" if m == 144 else ("89 FIBO" if m == 89 else f"{m}d Gann")
            if rem < d_left:
                d_left, next_name, next_dt_str = rem, tag, dt_str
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
    solstice_near = check_solstice(last_dt + dt.timedelta(days=1))
    if solstice_near:
        reasons.append("SOLSTICE/EQUINOX")
        score += 3
    if (is_low and "BULLISH" in sec_bias) or ((not is_low) and "BEARISH" in sec_bias):
        reasons.append("SECTOR MATCH")
        score += 2
    if rvol >= 1.5:
        score += 2

    sq9, psq9 = calc_sq9(cmp), calc_sq9(prev_c)
    act_msg = ""
    if cmp > psq9["res_45"] and prev_c <= psq9["res_45"]:
        act_msg = f"BULLISH 45° BREAKOUT (> ₹{psq9['res_45']})"
    elif cmp < psq9["sup_45"] and prev_c >= psq9["sup_45"]:
        act_msg = f"BEARISH 45° BREAKDOWN (< ₹{psq9['sup_45']})"

    return {
        "name": name, "sector": sector, "tf": tf, "cmp": cmp,
        "bias": "BULLISH (BOTTOM-TO-TOP)" if is_low else "BEARISH (TOP-TO-BOTTOM)",
        "is_low": is_low, "base_date": base_dt.strftime("%Y-%m-%d"), "base_price": base_p,
        "days_passed": days_passed, "level_45": sq9["res_45"] if is_low else sq9["sup_45"],
        "next_cycle": next_name, "next_date": next_dt_str, "days_left": d_left,
        "rsi": rsi, "atr": atr, "rvol": rvol, "cycles": cycles_map,
        "price_time_squared": is_pts, "solstice_near": solstice_near, "sq9_levels": sq9,
        "is_alert": is_alert, "act_msg": act_msg, "reasons": " + ".join(reasons), "score": score, "df": df
    }

def generate_chart(item, filename):
    df = item["df"].iloc[-120:].copy()
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df.index, df["Close"], label="Close Price", color="#38bdf8", linewidth=2)
    b_dt = pd.to_datetime(item["base_date"])
    if b_dt >= df.index[0]:
        ax.axvline(b_dt, color="#facc15", linestyle="--", linewidth=1.6, label=f"Base Date: {item['base_date']} (₹{item['base_price']})")
    sq = item["sq9_levels"]
    ax.axhline(sq["res_45"], color="#4ade80", linestyle=":", label=f"45° Res: ₹{sq['res_45']}")
