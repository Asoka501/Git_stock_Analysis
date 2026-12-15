import base64
import datetime as dt
import json
import math
import platform
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# Cross-platform Japanese font setup (Windows / Linux GitHub Actions / macOS)
if platform.system() == "Windows":
    plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
elif platform.system() == "Darwin":
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "IPAGothic", "IPAexGothic", "TakaoGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
QLIB_CSV_DIR = PROC_DIR / "qlib_csv"
CHART_DIR = REPO_ROOT / "charts"
REPORT_DIR = REPO_ROOT / "reports"

for d in [RAW_DIR, PROC_DIR, QLIB_CSV_DIR, CHART_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

BENCHMARKS = {
    "1306.T": "TOPIX",
    "1321.T": "日経225",
    "1343.T": "東証REIT",
    "1489.T": "日経高配当50",
}

SECTORS = {
    "1617.T": "食品",
    "1618.T": "エネルギー資源",
    "1619.T": "建設・資材",
    "1620.T": "素材・化学",
    "1621.T": "医薬品",
    "1622.T": "自動車・輸送機",
    "1623.T": "鉄鋼・非鉄",
    "1624.T": "機械",
    "1625.T": "電機・精密",
    "1626.T": "情報通信・サービス",
    "1627.T": "電力・ガス",
    "1628.T": "運輸・物流",
    "1629.T": "商社・卸売",
    "1630.T": "小売",
    "1631.T": "銀行",
    "1632.T": "金融(除く銀行)",
    "1633.T": "不動産",
}

SECTOR_CATEGORIES = {
    "1617.T": "ディフェンシブ",
    "1621.T": "ディフェンシブ",
    "1627.T": "ディフェンシブ",
    "1630.T": "ディフェンシブ",
    "1626.T": "内需・グロース",
    "1619.T": "内需・金利/建設",
    "1628.T": "内需・物流",
    "1633.T": "内需・金利/建設",
    "1631.T": "金融",
    "1632.T": "金融",
    "1618.T": "資源・素材",
    "1620.T": "資源・素材",
    "1623.T": "資源・素材",
    "1629.T": "資源・素材",
    "1622.T": "外需・製造",
    "1624.T": "外需・製造",
    "1625.T": "外需・製造",
}

# NISA High-Dividend Watchlist (with Japanese fund mapping & Rakuten NISA eligibility)
NISA_WATCHLIST = [
    {
        "id": "1489_tracers",
        "ticker": "1489.T",
        "name": "日経高配当50 (Tracers/1489)",
        "short_name": "日経高配当50",
        "currency": "JPY",
        "market": "日本株",
        "fee_fund": "0.10725% (Tracers)",
        "fee_etf": "0.308% (1489)",
        "payout_months": "奇数月 (Tracers) / 1・4・7・10月 (1489)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (投信・ETFとも可)",
        "note": "Tracersは奇数月分配＆超低コスト。1489は同一指数の東証ETFで長期実測プロキシ。",
        "color": "#10b981",
    },
    {
        "id": "schd_jpy",
        "ticker": "SCHD",
        "name": "米国SCHD 円換算 (楽天/SBI-SCHD)",
        "short_name": "米国SCHD(円)",
        "currency": "USD",
        "market": "米国株",
        "fee_fund": "0.1238% (楽天SCHD)",
        "fee_etf": "0.06% (本家SCHD)",
        "payout_months": "2・5・8・11月 (楽天) / 3・6・9・12月 (SBI)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (楽天SCHD)",
        "note": "財務健全＋10年連続配当フィルタ。分配金に米国現地課税10%あり。",
        "color": "#3b82f6",
    },
    {
        "id": "vym_jpy",
        "ticker": "VYM",
        "name": "米国VYM 円換算 (楽天VYM連動)",
        "short_name": "米国VYM(円)",
        "currency": "USD",
        "market": "米国株",
        "fee_fund": "約0.172% (楽天VYM)",
        "fee_etf": "0.04%〜0.06% (本家VYM)",
        "payout_months": "1・4・7・10月 (楽天VYM)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (楽天VYM)",
        "note": "約500〜600銘柄の超分散高配当。大型バリュー中心で値動き安定。",
        "color": "#06b6d4",
    },
    {
        "id": "dgro_jpy",
        "ticker": "DGRO",
        "name": "米国連続増配 DGRO 円換算 (2014連動)",
        "short_name": "米国DGRO(円)",
        "currency": "USD",
        "market": "米国株",
        "fee_fund": "約0.209% (東証2014)",
        "fee_etf": "0.08% (本家DGRO)",
        "payout_months": "年4回 (2014 / DGRO)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (東証2014 / 米国DGRO)",
        "note": "5年以上連続増配＋配当性向75%未満。利回りより増配と株価成長重視。",
        "color": "#a855f7",
    },
    {
        "id": "1478_jpy",
        "ticker": "1478.T",
        "name": "iS MSCIジャパン高配当 (1478)",
        "short_name": "MSCI日本高配当(1478)",
        "currency": "JPY",
        "market": "日本株",
        "fee_fund": "—",
        "fee_etf": "約0.209%",
        "payout_months": "2・8月 (年2回)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (東証ETF)",
        "note": "ROE・財務健全性・配当持続性で厳選。減配リスクと暴落耐性を重視。",
        "color": "#f59e0b",
    },
    {
        "id": "1651_jpy",
        "ticker": "1651.T",
        "name": "iFreeETF TOPIX高配当40 (1651)",
        "short_name": "TOPIX高配当40(1651)",
        "currency": "JPY",
        "market": "日本株",
        "fee_fund": "—",
        "fee_etf": "約0.209%",
        "payout_months": "1・4・7・10月 (年4回)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (東証ETF)",
        "note": "TOPIX100（超大型株）から予想配当利回り上位40銘柄を厳選。",
        "color": "#ec4899",
    },
    {
        "id": "2564_jpy",
        "ticker": "2564.T",
        "name": "GX スーパーディビィデンド日本 (2564)",
        "short_name": "GX超高配当日本(2564)",
        "currency": "JPY",
        "market": "日本株",
        "fee_fund": "—",
        "fee_etf": "約0.429%",
        "payout_months": "1・4・7・10月 (年4回)",
        "nisa_slot": "成長投資枠のみ",
        "rakuten_ok": "○ (東証ETF)",
        "note": "日本株＋J-REITから予想利回り上位25銘柄を均等組入。利回り重視型。",
        "color": "#f97316",
    },
]

DEFENSIVE_TICKERS = ["1617.T", "1621.T", "1627.T", "1630.T"]
CYCLICAL_TICKERS = ["1618.T", "1620.T", "1622.T", "1623.T", "1624.T", "1625.T", "1629.T", "1631.T"]

START_DATE = "2008-01-01"
ONE_WAY_COST = 0.001  # 片道0.1%


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def clean_etf_history(ticker: str, save_raw: bool = True) -> pd.DataFrame:
    """
    Yahoo Financeの元データを data/raw/ にそのまま保存しつつ、
    日本株/米国ETF特有の分割・逆分割境界スパイクおよび負のAdj Closeバグを自動修復し、
    配当込みトータルリターン基準のクリーンな日次OHLCV（+ split調整済価格・配当）を構築する。
    """
    tk = yf.Ticker(ticker)
    df = tk.history(start=START_DATE, auto_adjust=False)
    if df.empty:
        return pd.DataFrame()

    df = df.dropna(subset=["Close"]).copy()
    df = df[df["Close"] > 0].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    if df.empty:
        return pd.DataFrame()

    if save_raw:
        safe_code = ticker.replace(".T", "").replace("=", "_")
        raw_out = df.reset_index().rename(columns={"Date": "date"})
        raw_out["date"] = pd.to_datetime(raw_out["date"]).dt.strftime("%Y-%m-%d")
        raw_cols = [c for c in ["date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"] if c in raw_out.columns]
        raw_out[raw_cols].to_csv(RAW_DIR / f"RAW_{safe_code}.csv", index=False)

    close_raw = df["Close"].astype(float).values.copy()
    open_raw = df["Open"].astype(float).values.copy()
    high_raw = df["High"].astype(float).values.copy()
    low_raw = df["Low"].astype(float).values.copy()
    vol_raw = df["Volume"].astype(float).values.copy()
    divs = df["Dividends"].fillna(0.0).astype(float).values if "Dividends" in df.columns else np.zeros(len(df))
    splits = df["Stock Splits"].fillna(0.0).astype(float).values if "Stock Splits" in df.columns else np.zeros(len(df))

    cum_split_mult = np.ones(len(df), dtype=float)
    for i in range(1, len(df)):
        prev_c = close_raw[i - 1]
        curr_c = close_raw[i]
        if prev_c <= 0 or curr_c <= 0:
            cum_split_mult[i] = cum_split_mult[i - 1]
            continue

        ratio = curr_c / prev_c
        mult = 1.0
        if splits[i] > 0:
            expected_ratio = 1.0 / splits[i]
            if abs(math.log(ratio / expected_ratio)) < 0.25:
                mult = splits[i]
        if mult == 1.0 and (ratio > 1.35 or ratio < 0.70):
            if ratio < 0.70:
                cand = round(1.0 / ratio)
                if cand >= 2 and abs(math.log(ratio * cand)) < 0.20:
                    mult = float(cand)
            else:
                cand = round(ratio)
                if cand >= 2 and abs(math.log(ratio / cand)) < 0.20:
                    mult = 1.0 / float(cand)

        cum_split_mult[i] = cum_split_mult[i - 1] * mult

    norm_factor = cum_split_mult / cum_split_mult[-1]
    c_split = close_raw * norm_factor
    o_split = np.where(open_raw > 0, open_raw * norm_factor, c_split)
    h_split = np.where(high_raw > 0, high_raw * norm_factor, c_split)
    l_split = np.where(low_raw > 0, low_raw * norm_factor, c_split)
    div_split = divs * norm_factor

    # Deduplicate Yahoo Finance adjacent-day duplicate dividend entries (within 10 days with similar amount)
    div_clean = np.where(div_split < 0.15 * np.maximum(c_split, 1e-6), div_split, 0.0).copy()
    last_div_date = None
    last_div_val = 0.0
    for i in range(len(df)):
        if div_clean[i] > 0:
            cur_dt = df.index[i]
            if last_div_date is not None and (cur_dt - last_div_date).days <= 10 and abs(div_clean[i] - last_div_val) / max(last_div_val, 1e-9) < 0.15:
                div_clean[i] = 0.0
            else:
                last_div_date = cur_dt
                last_div_val = div_clean[i]

    tr_mult = np.ones(len(df), dtype=float)
    for i in range(1, len(df)):
        d = div_clean[i] if (0 < div_clean[i] < 0.15 * c_split[i - 1]) else 0.0
        day_tr = (c_split[i] + d) / c_split[i - 1]
        if day_tr > 1.25 or day_tr < 0.75:
            day_tr = 1.0
        tr_mult[i] = tr_mult[i - 1] * day_tr

    tr_close = close_raw[-1] * (tr_mult / tr_mult[-1])
    price_to_tr_ratio = tr_close / c_split
    total_factor = norm_factor * price_to_tr_ratio

    clean_df = pd.DataFrame({
        "open": o_split * price_to_tr_ratio,
        "high": h_split * price_to_tr_ratio,
        "low": l_split * price_to_tr_ratio,
        "close": tr_close,
        "price_split": c_split,
        "div_split": div_clean,
        "volume": vol_raw,
        "factor": total_factor,
    }, index=df.index)

    clean_df["high"] = clean_df[["open", "high", "close"]].max(axis=1)
    clean_df["low"] = clean_df[["open", "low", "close"]].min(axis=1)
    return clean_df


def fetch_and_clean_all():
    all_tickers = list(BENCHMARKS.keys()) + list(SECTORS.keys())
    ohlcv = {}
    closes = {}
    volumes = {}

    for t in all_tickers:
        df = clean_etf_history(t, save_raw=True)
        if df.empty:
            print(f"[WARN] Empty {t}")
            continue
        max_abs_ret = df["close"].pct_change().abs().max()
        min_price = df["close"].min()
        print(f"  {t}: {len(df)} rows ({df.index.min().date()}..{df.index.max().date()}), min={min_price:.2f}, max_daily_move={max_abs_ret*100:.2f}%")

        qlib_df = df.reset_index().rename(columns={"Date": "date"})
        qlib_df["date"] = pd.to_datetime(qlib_df["date"]).dt.strftime("%Y-%m-%d")
        symbol = t.split(".")[0]
        qlib_df[["date", "open", "high", "low", "close", "volume", "factor"]].to_csv(
            QLIB_CSV_DIR / f"JP{symbol}.csv", index=False
        )
        ohlcv[t] = df
        closes[t] = df["close"]
        volumes[t] = df["volume"]

    close_df = pd.DataFrame(closes).sort_index()
    vol_df = pd.DataFrame(volumes).sort_index()
    return ohlcv, close_df, vol_df


def calc_perf_metrics(ret_series: pd.Series, periods_per_year: int = 12) -> dict:
    s = ret_series.dropna()
    if len(s) < 2:
        return {}
    cum = (1.0 + s).cumprod()
    cagr = cum.iloc[-1] ** (periods_per_year / len(s)) - 1.0
    vol = s.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = cagr / vol if vol > 0 else np.nan
    downside = s[s < 0].std(ddof=1) * np.sqrt(periods_per_year) if (s < 0).any() else np.nan
    sortino = cagr / downside if (downside and downside > 0) else np.nan
    mdd = (cum / cum.cummax() - 1.0).min()
    win_rate = (s > 0).mean()
    return {
        "CAGR(%)": round(float(cagr * 100), 2),
        "Vol(%)": round(float(vol * 100), 2),
        "Sharpe": round(float(sharpe), 2) if pd.notna(sharpe) else 0.0,
        "Sortino": round(float(sortino), 2) if pd.notna(sortino) else 0.0,
        "MaxDD(%)": round(float(mdd * 100), 2),
        "WinRate(%)": round(float(win_rate * 100), 1),
        "N": int(len(s)),
    }


def analyze_sector_overview(close_df: pd.DataFrame) -> pd.DataFrame:
    m_price = close_df.resample("ME").last()
    m_ret = m_price.pct_change()
    bench = m_ret["1306.T"]

    rows = []
    for t, name in list(BENCHMARKS.items()) + list(SECTORS.items()):
        if t not in m_ret.columns:
            continue
        s = m_ret[t].dropna()
        aligned = pd.concat([s, bench], axis=1, keys=["s", "b"]).dropna()
        if len(aligned) < 3:
            continue
        metrics = calc_perf_metrics(aligned["s"], 12)
        cov = np.cov(aligned["s"], aligned["b"])
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        corr = aligned["s"].corr(aligned["b"])
        rows.append({
            "ticker": t.split(".")[0],
            "name": name,
            "category": SECTOR_CATEGORIES.get(t, "ベンチマーク"),
            "start": str(aligned.index.min().date()),
            "end": str(aligned.index.max().date()),
            **metrics,
            "Beta_TOPIX": round(float(beta), 2) if pd.notna(beta) else 0.0,
            "Corr_TOPIX": round(float(corr), 2) if pd.notna(corr) else 0.0,
        })
    return pd.DataFrame(rows)


def analyze_monthly_anomalies(close_df: pd.DataFrame, split_year: int = 2016):
    m_price = close_df.resample("ME").last()
    m_ret = m_price.pct_change()
    bench = m_ret["1306.T"]
    topix_monthly = {str(m): round(float(bench[bench.index.month == m].mean() * 100), 2) for m in range(1, 13)}

    rows = []
    for t, name in SECTORS.items():
        if t not in m_ret.columns:
            continue
        s = m_ret[t].dropna()
        ex = (s - bench).dropna()

        for m in range(1, 13):
            rm = s[s.index.month == m]
            exm = ex[ex.index.month == m]
            if len(rm) < 2:
                continue
            t_stat, p_val = stats.ttest_1samp(rm, 0.0) if len(rm) >= 2 else (0.0, 1.0)
            ex_t, ex_p = stats.ttest_1samp(exm, 0.0) if len(exm) >= 2 else (0.0, 1.0)
            if math.isnan(p_val):
                t_stat, p_val = 0.0, 1.0
            if math.isnan(ex_p):
                ex_t, ex_p = 0.0, 1.0

            rm_first = rm[rm.index.year <= split_year]
            rm_second = rm[rm.index.year > split_year]
            ex_first = exm[exm.index.year <= split_year]
            ex_second = exm[exm.index.year > split_year]

            rows.append({
                "ticker": t.split(".")[0],
                "sector": name,
                "category": SECTOR_CATEGORIES[t],
                "month": m,
                "n_years": int(len(rm)),
                "mean_ret_pct": round(float(rm.mean() * 100), 2),
                "median_ret_pct": round(float(rm.median() * 100), 2),
                "win_rate_pct": round(float((rm > 0).mean() * 100), 1),
                "excess_pct": round(float(exm.mean() * 100), 2),
                "ex_win_rate_pct": round(float((exm > 0).mean() * 100), 1),
                "t_stat": round(float(t_stat), 2),
                "p_val": round(float(p_val), 4),
                "ex_t_stat": round(float(ex_t), 2),
                "ex_p_val": round(float(ex_p), 4),
                "first_half_pct": round(float(rm_first.mean() * 100), 2) if len(rm_first) else None,
                "second_half_pct": round(float(rm_second.mean() * 100), 2) if len(rm_second) else None,
                "ex_first_pct": round(float(ex_first.mean() * 100), 2) if len(ex_first) else None,
                "ex_second_pct": round(float(ex_second.mean() * 100), 2) if len(ex_second) else None,
            })

    df = pd.DataFrame(rows)
    df["p_fdr"] = multipletests(df["p_val"], method="fdr_bh")[1].round(4)
    df["ex_p_fdr"] = multipletests(df["ex_p_val"], method="fdr_bh")[1].round(4)
    df["consistent_sign"] = (df["first_half_pct"].fillna(0) * df["second_half_pct"].fillna(0)) > 0
    df["ex_consistent_sign"] = (df["ex_first_pct"].fillna(0) * df["ex_second_pct"].fillna(0)) > 0

    pivot_ret = df.pivot(index="sector", columns="month", values="mean_ret_pct")
    pivot_ex = df.pivot(index="sector", columns="month", values="excess_pct")
    return df, pivot_ret, pivot_ex, topix_monthly


def analyze_calendar_anomalies(close_df: pd.DataFrame):
    m_price = close_df.resample("ME").last()
    m_ret = m_price.pct_change()

    sim_rows = []
    for t, name in [("1306.T", "TOPIX")] + list(SECTORS.items()):
        if t not in m_ret.columns:
            continue
        s = m_ret[t].dropna()
        winter = s[s.index.month.isin([11, 12, 1, 2, 3, 4])]
        summer = s[s.index.month.isin([5, 6, 7, 8, 9, 10])]
        if len(winter) < 2 or len(summer) < 2:
            continue
        t_stat, p_val = stats.ttest_ind(winter, summer, equal_var=False)
        w_std = winter.std() * np.sqrt(12)
        s_std = summer.std() * np.sqrt(12)
        sim_rows.append({
            "ticker": t.split(".")[0],
            "sector": name,
            "category": SECTOR_CATEGORIES.get(t, "ベンチマーク"),
            "winter_avg_m(%)": round(float(winter.mean() * 100), 2),
            "summer_avg_m(%)": round(float(summer.mean() * 100), 2),
            "diff_w_minus_s(%)": round(float((winter.mean() - summer.mean()) * 100), 2),
            "winter_sharpe": round(float((winter.mean() * 12) / w_std), 2) if w_std > 0 else 0.0,
            "summer_sharpe": round(float((summer.mean() * 12) / s_std), 2) if s_std > 0 else 0.0,
            "p_val": round(float(p_val), 4) if not math.isnan(p_val) else 1.0,
        })
    sim_df = pd.DataFrame(sim_rows).sort_values("diff_w_minus_s(%)", ascending=False)

    d_ret = close_df.pct_change()
    topix_d = d_ret["1306.T"].dropna()
    dates = topix_d.index
    ym = dates.to_period("M")
    day_from_start = dates.to_series().groupby(ym).cumcount() + 1
    day_from_end = dates.to_series().groupby(ym).cumcount(ascending=False) + 1
    is_tom = (day_from_start <= 3) | (day_from_end <= 2)

    tom_rows = []
    for t, name in [("1306.T", "TOPIX"), ("1321.T", "日経225")] + list(SECTORS.items()):
        if t not in d_ret.columns:
            continue
        s = d_ret[t].dropna()
        mask = is_tom.reindex(s.index).fillna(False).astype(bool)
        r_tom = s[mask]
        r_other = s[~mask]
        t_stat, p_val = stats.ttest_ind(r_tom, r_other, equal_var=False)
        tom_rows.append({
            "sector": name,
            "TOM_daily_bps": round(float(r_tom.mean() * 10000), 2),
            "Other_daily_bps": round(float(r_other.mean() * 10000), 2),
            "Diff_bps": round(float((r_tom.mean() - r_other.mean()) * 10000), 2),
            "p_val": round(float(p_val), 4) if not math.isnan(p_val) else 1.0,
        })
    tom_df = pd.DataFrame(tom_rows).sort_values("Diff_bps", ascending=False)

    dow_map = {0: "月曜", 1: "火曜", 2: "水曜", 3: "木曜", 4: "金曜"}
    dow_rows = []
    for d_idx, d_name in dow_map.items():
        r = topix_d[topix_d.index.dayofweek == d_idx]
        t_stat, p_val = stats.ttest_1samp(r, 0.0)
        dow_rows.append({
            "day": d_name,
            "mean_bps": round(float(r.mean() * 10000), 2),
            "win_rate(%)": round(float((r > 0).mean() * 100), 1),
            "n_days": int(len(r)),
            "p_val": round(float(p_val), 4) if not math.isnan(p_val) else 1.0,
        })
    dow_df = pd.DataFrame(dow_rows)

    mar_sep_rows = []
    for month_num, label in [(3, "3月本決算月"), (9, "9月中間決算月")]:
        for t, name in [("1306.T", "TOPIX"), ("1631.T", "銀行"), ("1629.T", "商社・卸売"), ("1623.T", "鉄鋼・非鉄"), ("1617.T", "食品"), ("1627.T", "電力・ガス")]:
            s = d_ret[t].dropna()
            s_m = s[s.index.month == month_num]
            pre_rets, post_rets = [], []
            for yr, grp in s_m.groupby(s_m.index.year):
                if len(grp) < 15:
                    continue
                pre_rets.append((1 + grp.iloc[:-3]).prod() - 1)
                post_rets.append((1 + grp.iloc[-3:]).prod() - 1)
            if not pre_rets:
                continue
            mar_sep_rows.append({
                "period": label,
                "sector": name,
                "前半〜権利付(平均%)": round(float(np.mean(pre_rets) * 100), 2),
                "前半勝率(%)": round(float(np.mean([x > 0 for x in pre_rets]) * 100), 1),
                "月末3営業日(平均%)": round(float(np.mean(post_rets) * 100), 2),
                "月末3日勝率(%)": round(float(np.mean([x > 0 for x in post_rets]) * 100), 1),
            })
    mar_sep_df = pd.DataFrame(mar_sep_rows)
    return sim_df, tom_df, dow_df, mar_sep_df


def build_window_bundle(close_df: pd.DataFrame, key: str, label: str, years: int | None):
    end_dt = close_df.index.max()
    if years is not None:
        # Include 1 extra month so pct_change() covers exact N years
        start_cut = end_dt - pd.DateOffset(years=years, months=1)
        sub_df = close_df[close_df.index >= start_cut].copy()
        split_year = int((end_dt - pd.DateOffset(years=years // 2)).year)
    else:
        sub_df = close_df.copy()
        split_year = 2016

    ov_df = analyze_sector_overview(sub_df)
    anom_df, pivot_ret, pivot_ex, topix_monthly = analyze_monthly_anomalies(sub_df, split_year=split_year)
    sim_df, tom_df, dow_df, mar_sep_df = analyze_calendar_anomalies(sub_df)

    if years is None:
        robust_pos = anom_df[
            (anom_df["consistent_sign"]) & (anom_df["first_half_pct"] > 0.5) & (anom_df["second_half_pct"] > 0.5) & (anom_df["p_val"] < 0.05)
        ].sort_values("mean_ret_pct", ascending=False)
        robust_ex_pos = anom_df[
            (anom_df["ex_consistent_sign"]) & (anom_df["ex_first_pct"] > 0.3) & (anom_df["ex_second_pct"] > 0.3) & (anom_df["ex_p_val"] < 0.05)
        ].sort_values("excess_pct", ascending=False)
        robust_ex_neg = anom_df[
            (anom_df["ex_consistent_sign"]) & (anom_df["ex_first_pct"] < -0.3) & (anom_df["ex_second_pct"] < -0.3) & (anom_df["ex_p_val"] < 0.05)
        ].sort_values("excess_pct", ascending=True)
    else:
        # For 5y/3y, sample count per month is 3-5, so highlight highest win-rate & return pairs
        robust_pos = anom_df[
            (anom_df["win_rate_pct"] >= 66.0) & (anom_df["mean_ret_pct"] > 1.5)
        ].sort_values(["win_rate_pct", "mean_ret_pct"], ascending=[False, False])
        robust_ex_pos = anom_df[
            (anom_df["ex_win_rate_pct"] >= 66.0) & (anom_df["excess_pct"] > 1.0)
        ].sort_values(["ex_win_rate_pct", "excess_pct"], ascending=[False, False])
        robust_ex_neg = anom_df[
            (anom_df["ex_win_rate_pct"] <= 34.0) & (anom_df["excess_pct"] < -1.0)
        ].sort_values(["ex_win_rate_pct", "excess_pct"], ascending=[True, True])

    actual_start = str(sub_df.resample("ME").last().pct_change().dropna(how="all").index.min().date())
    actual_end = str(sub_df.index.max().date())

    bundle = {
        "key": key,
        "label": label,
        "start": actual_start,
        "end": actual_end,
        "fdr_sig_count": int((anom_df["p_fdr"] < 0.10).sum()),
        "total_pairs": int(len(anom_df)),
        "topix_monthly": topix_monthly,
        "monthly_matrix": [
            {"sector": idx, **{str(m): float(pivot_ret.loc[idx, m]) for m in range(1, 13)}}
            for idx in pivot_ret.index
        ],
        "monthly_excess_matrix": [
            {"sector": idx, **{str(m): float(pivot_ex.loc[idx, m]) for m in range(1, 13)}}
            for idx in pivot_ex.index
        ],
        "robust_pos": robust_pos[["sector", "month", "n_years", "mean_ret_pct", "win_rate_pct", "first_half_pct", "second_half_pct", "p_val"]].head(8).to_dict(orient="records"),
        "robust_ex_pos": robust_ex_pos[["sector", "month", "n_years", "excess_pct", "ex_win_rate_pct", "ex_first_pct", "ex_second_pct", "ex_p_val"]].head(8).to_dict(orient="records"),
        "robust_ex_neg": robust_ex_neg[["sector", "month", "n_years", "excess_pct", "ex_win_rate_pct", "ex_first_pct", "ex_second_pct", "ex_p_val"]].head(8).to_dict(orient="records"),
        "overview": ov_df.to_dict(orient="records"),
        "sell_in_may": sim_df.to_dict(orient="records"),
        "turn_of_month": tom_df.to_dict(orient="records"),
        "day_of_week": dow_df.to_dict(orient="records"),
        "mar_sep_dividend": mar_sep_df.to_dict(orient="records"),
    }
    return bundle, ov_df, anom_df, pivot_ret, pivot_ex, topix_monthly, sim_df, tom_df, dow_df, mar_sep_df


def analyze_nisa_watchlist(ohlcv_existing: dict, close_df_existing: pd.DataFrame):
    """NISA高配当ウォッチ7銘柄（＋TOPIX比較）の円建て3年/5年/全期間・分配利回り・増配推移・月別買い場を算出"""
    print("Step 6.5: Fetching & analyzing NISA High-Dividend Watchlist (JPY Total Return)...")
    fx_df = clean_etf_history("USDJPY=X", save_raw=True)
    fx_close = fx_df["close"].sort_index()
    latest_fx = round(float(fx_close.iloc[-1]), 2)
    fx_3y_ago = float(fx_close[fx_close.index >= fx_close.index.max() - pd.DateOffset(years=3)].iloc[0])
    fx_5y_ago = float(fx_close[fx_close.index >= fx_close.index.max() - pd.DateOffset(years=5)].iloc[0])

    nisa_tr_jpy = {}
    nisa_tr_usd = {}
    nisa_dfs = {}

    for item in NISA_WATCHLIST:
        t = item["ticker"]
        df = ohlcv_existing[t] if t in ohlcv_existing else clean_etf_history(t, save_raw=True)
        if df.empty:
            print(f"  [WARN] NISA ticker empty: {t}")
            continue
        nisa_dfs[t] = df
        if item["currency"] == "USD":
            fx_aligned = fx_close.reindex(df.index, method="ffill").bfill()
            jpy_tr = df["close"] * fx_aligned
            nisa_tr_jpy[item["id"]] = jpy_tr
            nisa_tr_usd[item["id"]] = df["close"]
        else:
            nisa_tr_jpy[item["id"]] = df["close"]
            nisa_tr_usd[item["id"]] = None

        # Also export Qlib-compatible CSV for non-benchmark NISA ETFs
        if t not in ohlcv_existing:
            qdf = df.reset_index().rename(columns={"Date": "date"})
            qdf["date"] = pd.to_datetime(qdf["date"]).dt.strftime("%Y-%m-%d")
            sym = t.replace(".T", "")
            qdf[["date", "open", "high", "low", "close", "volume", "factor"]].to_csv(
                QLIB_CSV_DIR / f"NISA_{sym}.csv", index=False
            )

    # Include TOPIX (1306.T) as reference benchmark
    topix_series = close_df_existing["1306.T"].dropna()
    end_dt = topix_series.index.max()

    def build_equity(series_map: dict, years: int):
        cut = end_dt - pd.DateOffset(years=years)
        panel = pd.DataFrame(series_map).resample("ME").last().ffill()
        panel = panel[panel.index >= cut].dropna(how="all")
        out = {}
        for k in panel.columns:
            s = panel[k].dropna()
            if len(s) >= 2:
                norm = (s / s.iloc[0]) * 100.0
                out[k] = [round(float(v), 1) if pd.notna(v) else None for v in norm.reindex(panel.index)]
        return {
            "dates": [str(d.date())[:7] for d in panel.index],
            "series": out,
        }

    eq_map = {"topix": topix_series, **nisa_tr_jpy}
    equity_5y = build_equity(eq_map, 5)
    equity_3y = build_equity(eq_map, 3)

    rows = []
    monthly_5y_list = []
    monthly_3y_list = []
    topix_m_ret = topix_series.resample("ME").last().pct_change().dropna()
    topix_m_5y = topix_m_ret[topix_m_ret.index >= end_dt - pd.DateOffset(years=5)]
    topix_m_3y = topix_m_ret[topix_m_ret.index >= end_dt - pd.DateOffset(years=3)]

    for item in NISA_WATCHLIST:
        t = item["ticker"]
        if item["id"] not in nisa_tr_jpy:
            continue
        df = nisa_dfs[t]
        jpy_s = nisa_tr_jpy[item["id"]].dropna()
        m_jpy = jpy_s.resample("ME").last().pct_change().dropna()

        m_5y = m_jpy[m_jpy.index >= end_dt - pd.DateOffset(years=5)]
        m_3y = m_jpy[m_jpy.index >= end_dt - pd.DateOffset(years=3)]

        met_all = calc_perf_metrics(m_jpy, 12)
        met_5y = calc_perf_metrics(m_5y, 12)
        met_3y = calc_perf_metrics(m_3y, 12)

        usd_cagr_3y = None
        usd_cagr_5y = None
        if nisa_tr_usd[item["id"]] is not None:
            m_usd = nisa_tr_usd[item["id"]].resample("ME").last().pct_change().dropna()
            usd_cagr_5y = calc_perf_metrics(m_usd[m_usd.index >= end_dt - pd.DateOffset(years=5)], 12).get("CAGR(%)")
            usd_cagr_3y = calc_perf_metrics(m_usd[m_usd.index >= end_dt - pd.DateOffset(years=3)], 12).get("CAGR(%)")

        # TTM Dividend Yield & TTM 3-year Dividend CAGR (immune to partial calendar year)
        last_price = float(df["price_split"].iloc[-1])
        last_dt = df.index.max()
        ttm_div = float(df.loc[df.index > last_dt - pd.Timedelta(days=365), "div_split"].sum())
        ttm_yield = round((ttm_div / last_price) * 100.0, 2) if last_price > 0 else 0.0

        ttm_3y_ago = float(df.loc[
            (df.index > last_dt - pd.Timedelta(days=365 * 4)) & (df.index <= last_dt - pd.Timedelta(days=365 * 3)),
            "div_split"
        ].sum())
        div_cagr_3y = None
        if ttm_div > 0 and ttm_3y_ago > 0:
            raw_cagr = ((ttm_div / ttm_3y_ago) ** (1 / 3) - 1) * 100
            # Guard against extreme split-metadata outlier on older dividends (>50% or <-40%)
            if -40.0 <= raw_cagr <= 60.0:
                div_cagr_3y = round(float(raw_cagr), 2)

        ann_div = df["div_split"].resample("YE").sum()
        ann_div_dict = {str(d.year): round(float(v), 2) for d, v in ann_div.items() if v > 0 and d.year >= 2020}

        # Monthly buy-opportunity pattern (5y & 3y)
        m_avg_5y = {str(m): round(float(m_5y[m_5y.index.month == m].mean() * 100), 2) for m in range(1, 13)}
        m_avg_3y = {str(m): round(float(m_3y[m_3y.index.month == m].mean() * 100), 2) for m in range(1, 13)}
        # Best dip months (lowest average return = potential buy/dip months) & strongest months
        sorted_m5 = sorted(m_avg_5y.items(), key=lambda kv: kv[1])
        dip_months = [int(kv[0]) for kv in sorted_m5[:2]]
        strong_months = [int(kv[0]) for kv in sorted_m5[-2:]][::-1]

        monthly_5y_list.append({"id": item["id"], "name": item["short_name"], "color": item["color"], **m_avg_5y})
        monthly_3y_list.append({"id": item["id"], "name": item["short_name"], "color": item["color"], **m_avg_3y})

        rows.append({
            **item,
            "start": str(jpy_s.index.min().date()),
            "end": str(jpy_s.index.max().date()),
            "latest_price": round(last_price, 2),
            "ttm_yield_pct": ttm_yield,
            "div_cagr_3y_pct": div_cagr_3y,
            "annual_divs": ann_div_dict,
            "cagr_3y": met_3y.get("CAGR(%)"),
            "vol_3y": met_3y.get("Vol(%)"),
            "sharpe_3y": met_3y.get("Sharpe"),
            "mdd_3y": met_3y.get("MaxDD(%)"),
            "win_3y": met_3y.get("WinRate(%)"),
            "cagr_5y": met_5y.get("CAGR(%)"),
            "vol_5y": met_5y.get("Vol(%)"),
            "sharpe_5y": met_5y.get("Sharpe"),
            "mdd_5y": met_5y.get("MaxDD(%)"),
            "win_5y": met_5y.get("WinRate(%)"),
            "cagr_all": met_all.get("CAGR(%)"),
            "sharpe_all": met_all.get("Sharpe"),
            "mdd_all": met_all.get("MaxDD(%)"),
            "usd_cagr_3y": usd_cagr_3y,
            "usd_cagr_5y": usd_cagr_5y,
            "dip_months_5y": dip_months,
            "strong_months_5y": strong_months,
        })

    # Save flat CSV summary
    flat_cols = [
        "ticker", "short_name", "market", "fee_fund", "fee_etf", "payout_months", "rakuten_ok",
        "ttm_yield_pct", "div_cagr_3y_pct",
        "cagr_3y", "vol_3y", "sharpe_3y", "mdd_3y",
        "cagr_5y", "vol_5y", "sharpe_5y", "mdd_5y",
        "usd_cagr_3y", "usd_cagr_5y",
    ]
    nisa_df = pd.DataFrame(rows)
    nisa_df[flat_cols].to_csv(PROC_DIR / "nisa_high_dividend.csv", index=False, encoding="utf-8-sig")

    nisa_bundle = {
        "fx": {
            "latest_usdjpy": latest_fx,
            "usdjpy_3y_chg_pct": round((latest_fx / fx_3y_ago - 1) * 100, 1),
            "usdjpy_5y_chg_pct": round((latest_fx / fx_5y_ago - 1) * 100, 1),
        },
        "topix_ref": {
            "3y": calc_perf_metrics(topix_m_3y, 12),
            "5y": calc_perf_metrics(topix_m_5y, 12),
            "monthly_5y": {str(m): round(float(topix_m_5y[topix_m_5y.index.month == m].mean() * 100), 2) for m in range(1, 13)},
            "monthly_3y": {str(m): round(float(topix_m_3y[topix_m_3y.index.month == m].mean() * 100), 2) for m in range(1, 13)},
        },
        "items": rows,
        "equity_5y": equity_5y,
        "equity_3y": equity_3y,
        "monthly_5y": monthly_5y_list,
        "monthly_3y": monthly_3y_list,
    }
    return nisa_bundle, nisa_df


def run_rule_backtests(close_df: pd.DataFrame):
    sector_cols = [c for c in SECTORS.keys() if c in close_df.columns]
    m_price = close_df.resample("ME").last()
    m_ret = m_price.pct_change()
    d_ret = close_df.ffill().pct_change()
    vol_60d = d_ret[sector_cols].rolling(60, min_periods=40).std().resample("ME").last().ffill()

    common_dates = m_ret.dropna(subset=sector_cols + ["1306.T", "1321.T"]).index[13:]
    equity_curves = {}

    def eval_strategy(name, weight_fn):
        rets, turnovers = [], []
        prev_w = {}
        for dt_i in common_dates:
            idx = m_ret.index.get_loc(dt_i)
            prev_dt = m_ret.index[idx - 1]
            w = weight_fn(prev_dt, dt_i, idx - 1)
            if not w:
                continue
            gross = sum(w[t] * m_ret.loc[dt_i, t] for t in w)
            all_keys = set(w.keys()) | set(prev_w.keys())
            to = 0.5 * sum(abs(w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_keys)
            net = gross - to * 2 * ONE_WAY_COST
            rets.append((dt_i, net))
            turnovers.append(to)
            prev_w = w
        s = pd.Series(dict(rets))
        metrics = calc_perf_metrics(s, 12)
        bench_s = m_ret.loc[s.index, "1306.T"]
        bench_cagr = calc_perf_metrics(bench_s, 12)["CAGR(%)"]
        metrics["Strategy"] = name
        metrics["Excess_CAGR(%)"] = round(metrics["CAGR(%)"] - bench_cagr, 2)
        metrics["Avg_Turnover(%)"] = round(float(np.mean(turnovers) * 100), 1)
        equity_curves[name] = (1.0 + s).cumprod() * 100.0
        return metrics, s

    mom_1m = m_price[sector_cols].pct_change(1)
    mom_3m = m_price[sector_cols].pct_change(3)
    mom_6m = m_price[sector_cols].pct_change(6)
    mom_12_1 = m_price[sector_cols].shift(1) / m_price[sector_cols].shift(12) - 1.0

    def topk_weights(signal_df, k=3, largest=True):
        def fn(prev_dt, dt_i, prev_idx):
            row = signal_df.loc[prev_dt].dropna()
            if len(row) < k:
                return {}
            picks = row.nlargest(k).index if largest else row.nsmallest(k).index
            return {p: 1.0 / k for p in picks}
        return fn

    def seasonal_weights(prev_dt, dt_i, prev_idx):
        if dt_i.month in [11, 12, 1, 2, 3, 4]:
            row = mom_3m.loc[prev_dt, CYCLICAL_TICKERS].dropna()
            picks = row.nlargest(4).index
            return {p: 1.0 / len(picks) for p in picks}
        else:
            return {p: 1.0 / len(DEFENSIVE_TICKERS) for p in DEFENSIVE_TICKERS}

    results = []
    for b_ticker, b_name in [("1306.T", "Benchmark: TOPIX (1306)"), ("1321.T", "Benchmark: 日経225 (1321)")]:
        bs = m_ret.loc[common_dates, b_ticker]
        m = calc_perf_metrics(bs, 12)
        b_ref = calc_perf_metrics(m_ret.loc[common_dates, "1306.T"], 12)["CAGR(%)"]
        m["Strategy"] = b_name
        m["Excess_CAGR(%)"] = round(m["CAGR(%)"] - b_ref, 2)
        m["Avg_Turnover(%)"] = 0.0
        equity_curves[b_name] = (1.0 + bs).cumprod() * 100.0
        results.append(m)

    ew_m, _ = eval_strategy("17セクター均等(毎月リバランス)", lambda p, d, i: {c: 1.0 / len(sector_cols) for c in sector_cols})
    results.append(ew_m)

    strategies = [
        ("モメンタム 1M Top3", topk_weights(mom_1m, 3, True)),
        ("モメンタム 3M Top3", topk_weights(mom_3m, 3, True)),
        ("モメンタム 6M Top3", topk_weights(mom_6m, 3, True)),
        ("クラシックモメンタム (12M-1M) Top3", topk_weights(mom_12_1, 3, True)),
        ("短期リバーサル (前月Worst3買い)", topk_weights(mom_1m, 3, False)),
        ("低ボラティリティ (60日Vol下位3)", topk_weights(vol_60d, 3, False)),
        ("季節ローテーション(冬シクリカル/夏ディフェンシブ)", seasonal_weights),
    ]
    for s_name, fn in strategies:
        m, _ = eval_strategy(s_name, fn)
        results.append(m)

    cols = ["Strategy", "CAGR(%)", "Excess_CAGR(%)", "Vol(%)", "Sharpe", "Sortino", "MaxDD(%)", "WinRate(%)", "Avg_Turnover(%)"]
    eq_df = pd.DataFrame(equity_curves).ffill().bfill()
    return pd.DataFrame(results)[cols], eq_df


def run_qlib_style_lgbm(ohlcv: dict, close_df: pd.DataFrame):
    sector_cols = [c for c in SECTORS.keys() if c in close_df.columns]
    bench_d = close_df["1306.T"]
    bench_m = bench_d.resample("ME").last().pct_change()

    panel_rows = []
    for t in sector_cols:
        df = ohlcv[t].copy()
        c = df["close"]
        v = df["volume"].replace(0, np.nan)
        r_d = c.pct_change()

        feat = pd.DataFrame(index=df.index)
        feat["ret_5d"] = c.pct_change(5)
        feat["ret_20d"] = c.pct_change(20)
        feat["ret_60d"] = c.pct_change(60)
        feat["ret_120d"] = c.pct_change(120)
        feat["ret_240d"] = c.pct_change(240)
        feat["mom_12m_1m"] = c.shift(20) / c.shift(240) - 1.0

        rel = c / bench_d.reindex(c.index).ffill()
        feat["rel_20d"] = rel.pct_change(20)
        feat["rel_60d"] = rel.pct_change(60)
        feat["rel_120d"] = rel.pct_change(120)

        feat["ma5_ratio"] = c / c.rolling(5).mean() - 1.0
        feat["ma20_ratio"] = c / c.rolling(20).mean() - 1.0
        feat["ma60_ratio"] = c / c.rolling(60).mean() - 1.0
        feat["ma120_ratio"] = c / c.rolling(120).mean() - 1.0
        feat["ma20_60_cross"] = c.rolling(20).mean() / c.rolling(60).mean() - 1.0

        feat["vol_20d"] = r_d.rolling(20).std()
        feat["vol_60d"] = r_d.rolling(60).std()
        feat["vol_ratio_20_60"] = feat["vol_20d"] / feat["vol_60d"]
        feat["dd_60d"] = c / c.rolling(60).max() - 1.0
        feat["downside_vol_60d"] = r_d.clip(upper=0).rolling(60).std()

        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        feat["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

        h_252 = c.rolling(252).max()
        l_252 = c.rolling(252).min()
        feat["pos_52w"] = (c - l_252) / (h_252 - l_252).replace(0, np.nan)
        feat["vol_chg_20_60"] = v.rolling(20).mean() / v.rolling(60).mean()

        feat_m = feat.resample("ME").last()
        feat_m["month_sin"] = np.sin(2 * np.pi * feat_m.index.month / 12.0)
        feat_m["month_cos"] = np.cos(2 * np.pi * feat_m.index.month / 12.0)

        price_m = c.resample("ME").last()
        next_ret = price_m.pct_change().shift(-1)
        next_ex = next_ret - bench_m.shift(-1)

        feat_m["next_ret"] = next_ret
        feat_m["next_ex"] = next_ex
        feat_m["ticker"] = t
        feat_m["date"] = feat_m.index
        panel_rows.append(feat_m)

    panel = pd.concat(panel_rows, ignore_index=True)
    feature_cols = [c for c in panel.columns if c not in ["next_ret", "next_ex", "ticker", "date"]]

    cs_features = [c for c in feature_cols if c not in ["month_sin", "month_cos"]]
    for col in cs_features:
        panel[col] = panel.groupby("date")[col].transform(lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-8))

    latest_all_date = panel["date"].max()
    latest_feature_rows = panel[(panel["date"] == latest_all_date)].dropna(subset=feature_cols).copy()

    panel = panel.dropna(subset=feature_cols + ["next_ex"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    test_years = sorted([y for y in panel["date"].dt.year.unique() if y >= 2017])
    preds, importances = [], []

    for ty in test_years:
        train_df = panel[panel["date"].dt.year < ty]
        test_df = panel[panel["date"].dt.year == ty].copy()
        if len(train_df) < 500 or len(test_df) == 0:
            continue
        model = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
        )
        model.fit(train_df[feature_cols], train_df["next_ex"])
        test_df["pred"] = model.predict(test_df[feature_cols])
        preds.append(test_df[["date", "ticker", "pred", "next_ret", "next_ex"]])
        importances.append(pd.Series(model.booster_.feature_importance(importance_type="gain"), index=feature_cols))

    pred_df = pd.concat(preds, ignore_index=True)
    imp_mean = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)

    ics, rank_ics, top3_rets, bot3_rets, bench_oos = [], [], [], [], []
    prev_picks = set()

    for dt_i, grp in pred_df.groupby("date"):
        if len(grp) < 10:
            continue
        ics.append(grp["pred"].corr(grp["next_ex"]))
        rank_ics.append(grp["pred"].corr(grp["next_ex"], method="spearman"))

        top3 = grp.nlargest(3, "pred")
        bot3 = grp.nsmallest(3, "pred")
        picks = set(top3["ticker"])
        to = len(picks - prev_picks) / 3.0 if prev_picks else 1.0
        net_top3 = top3["next_ret"].mean() - to * 2 * ONE_WAY_COST
        next_dt = dt_i + pd.offsets.MonthEnd(1)
        top3_rets.append((next_dt, net_top3))
        bot3_rets.append((next_dt, bot3["next_ret"].mean()))
        bench_oos.append((next_dt, bench_m.shift(-1).loc[dt_i]))
        prev_picks = picks

    s_top3 = pd.Series(dict(top3_rets)).dropna()
    s_bot3 = pd.Series(dict(bot3_rets)).dropna()
    s_bench = pd.Series(dict(bench_oos)).dropna()

    oos_eq = pd.DataFrame({
        "LightGBM Top3 (コスト控除後)": (1.0 + s_top3).cumprod() * 100.0,
        "TOPIX (1306)": (1.0 + s_bench).cumprod() * 100.0,
        "LightGBM Bottom3 (参考/グロス)": (1.0 + s_bot3).cumprod() * 100.0,
    })

    final_model = lgb.LGBMRegressor(
        n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=30,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
    )
    final_model.fit(panel[feature_cols], panel["next_ex"])
    if not latest_feature_rows.empty:
        sig_rows = latest_feature_rows.copy()
        sig_date = str(latest_all_date.date())
    else:
        sig_date = str(panel["date"].max().date())
        sig_rows = panel[panel["date"] == panel["date"].max()].copy()
    sig_rows["pred_excess_pct"] = (final_model.predict(sig_rows[feature_cols]) * 100).round(2)
    sig_rows["sector"] = sig_rows["ticker"].map(SECTORS)
    latest_signals = sig_rows[["ticker", "sector", "pred_excess_pct"]].sort_values("pred_excess_pct", ascending=False)

    summary = {
        "oos_start": str(s_top3.index.min().date()),
        "oos_end": str(s_top3.index.max().date()),
        "n_months": int(len(ics)),
        "IC_mean": round(float(np.nanmean(ics)), 4),
        "ICIR": round(float(np.nanmean(ics) / (np.nanstd(ics) + 1e-8)), 3),
        "RankIC_mean": round(float(np.nanmean(rank_ics)), 4),
        "RankICIR": round(float(np.nanmean(rank_ics) / (np.nanstd(rank_ics) + 1e-8)), 3),
        "LGBM_Top3_Net": calc_perf_metrics(s_top3, 12),
        "LGBM_Bottom3_Gross": calc_perf_metrics(s_bot3, 12),
        "TOPIX_SamePeriod": calc_perf_metrics(s_bench, 12),
        "Top10_Features": imp_mean.head(10).round(2).to_dict(),
        "Latest_Date": sig_date,
        "Latest_Signals": latest_signals.to_dict(orient="records"),
    }
    return summary, pred_df, imp_mean, oos_eq


def generate_charts(overview_df, pivot_ret, topix_monthly, sim_df, eq_df, oos_eq, imp_mean, windows_map, nisa_bundle):
    # Chart 1: Monthly Return Heatmap
    fig, ax = plt.subplots(figsize=(13, 8), dpi=180)
    order = pivot_ret.mean(axis=1).sort_values(ascending=False).index
    data_hm = pivot_ret.loc[order]
    data_hm.columns = [f"{m}月" for m in data_hm.columns]
    sns.heatmap(
        data_hm, annot=True, fmt=".2f", cmap="RdYlGn", center=0.8,
        cbar_kws={"label": "月次平均リターン (%)"}, linewidths=0.5, ax=ax
    )
    ax.set_title("TOPIX-17 セクター別 × 月次平均リターン ヒートマップ (全期間・配当込み%)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "01_monthly_heatmap.png")
    plt.close()

    # Chart 2: Sell in May
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=180)
    sim_plot = sim_df.sort_values("diff_w_minus_s(%)", ascending=True)
    y = np.arange(len(sim_plot))
    h = 0.36
    ax.barh(y + h / 2, sim_plot["winter_avg_m(%)"], height=h, label="冬相場 (11月〜4月)", color="#2563eb")
    ax.barh(y - h / 2, sim_plot["summer_avg_m(%)"], height=h, label="夏相場 (5月〜10月 / Sell in May)", color="#f97316")
    ax.axvline(0, color="#64748b", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sim_plot["sector"], fontsize=10)
    ax.set_xlabel("月次平均リターン (%)")
    ax.set_title("日本株セクター別「Sell in May」検証：冬相場(11-4月) vs 夏相場(5-10月)", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "02_sell_in_may.png")
    plt.close()

    # Chart 3: Risk-Return Scatter
    fig, ax = plt.subplots(figsize=(11, 7), dpi=180)
    sec_only = overview_df[overview_df["category"] != "ベンチマーク"].copy()
    palette = {
        "ディフェンシブ": "#10b981", "内需・グロース": "#06b6d4", "内需・金利/建設": "#3b82f6",
        "金融": "#8b5cf6", "資源・素材": "#f59e0b", "外需・製造": "#ef4444",
    }
    for cat, grp in sec_only.groupby("category"):
        ax.scatter(
            grp["Vol(%)"], grp["CAGR(%)"],
            s=np.clip(grp["Sharpe"] * 350, 80, 450),
            color=palette.get(cat, "#64748b"), alpha=0.85, edgecolors="white", linewidth=1.5, label=cat
        )
    for _, row in sec_only.iterrows():
        ax.annotate(f"{row['name']}\n(SR:{row['Sharpe']:.2f})", (row["Vol(%)"], row["CAGR(%)"]), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    topix_row = overview_df[overview_df["ticker"] == "1306"].iloc[0]
    ax.scatter(topix_row["Vol(%)"], topix_row["CAGR(%)"], marker="*", s=380, color="#111827", zorder=10, label="TOPIX (1306)")
    ax.annotate(f"TOPIX\n(SR:{topix_row['Sharpe']:.2f})", (topix_row["Vol(%)"], topix_row["CAGR(%)"]), xytext=(8, -10), textcoords="offset points", fontweight="bold", fontsize=9)
    ax.set_xlabel("年率ボラティリティ / リスク (%)")
    ax.set_ylabel("年率リターン / CAGR (%)")
    ax.set_title("TOPIX-17 リスク・リターン分布（バブルサイズ＝シャープレシオ）", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "03_risk_return_scatter.png")
    plt.close()

    # Chart 4: Strategy Backtest Equity Curves
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=180)
    pick_cols = [
        "Benchmark: TOPIX (1306)", "17セクター均等(毎月リバランス)",
        "季節ローテーション(冬シクリカル/夏ディフェンシブ)", "クラシックモメンタム (12M-1M) Top3",
        "低ボラティリティ (60日Vol下位3)", "モメンタム 1M Top3",
    ]
    colors = ["#475569", "#0ea5e9", "#10b981", "#8b5cf6", "#f59e0b", "#ef4444"]
    for col, c in zip(pick_cols, colors):
        if col in eq_df.columns:
            lw = 2.6 if ("季節" in col or "TOPIX" in col or "低ボラ" in col) else 1.5
            ls = "--" if "TOPIX" in col else "-"
            ax.plot(eq_df.index, eq_df[col], label=col, color=c, linewidth=lw, linestyle=ls)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mtick.ScalarFormatter())
    ax.set_yticks([100, 200, 300, 500, 800])
    ax.set_ylabel("累積資産推移（開始=100, 対数スケール）")
    ax.set_title("セクター・ローテーション戦略バックテスト累積推移（片道コスト0.1%控除）", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "04_strategy_backtest.png")
    plt.close()

    # Chart 5: Qlib Alpha158 + LightGBM OOS & Feature Importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.25, 1]})
    ax1.plot(oos_eq.index, oos_eq["LightGBM Top3 (コスト控除後)"], label="LightGBM Top3 (コスト控除後)", color="#2563eb", linewidth=2.4)
    ax1.plot(oos_eq.index, oos_eq["TOPIX (1306)"], label="TOPIX (1306)", color="#475569", linewidth=2.0, linestyle="--")
    ax1.plot(oos_eq.index, oos_eq["LightGBM Bottom3 (参考/グロス)"], label="LightGBM Bottom3 (下位予測)", color="#ef4444", linewidth=1.6, alpha=0.8)
    ax1.set_title("Qlib流 Walk-Forward LightGBM 累積リターン (完全OOS)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("累積指数 (開始=100)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9)

    top10 = imp_mean.head(10).sort_values(ascending=True)
    ax2.barh(top10.index, top10.values, color="#0ea5e9")
    ax2.set_title("LightGBM 特徴量重要度 Top10 (Gain平均)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Mean Gain")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "05_qlib_lgbm_oos.png")
    plt.close()

    # Chart 6: Monthly Sector Performance Line Chart
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=180)
    months = list(range(1, 13))
    month_labels = [f"{m}月" for m in months]
    featured = [
        ("商社・卸売", "#f59e0b"), ("電機・精密", "#ef4444"), ("銀行", "#8b5cf6"),
        ("情報通信・サービス", "#06b6d4"), ("食品", "#10b981"), ("小売", "#ec4899"), ("鉄鋼・非鉄", "#f97316"),
    ]
    for sec, col in featured:
        if sec in pivot_ret.index:
            ax.plot(month_labels, [pivot_ret.loc[sec, m] for m in months], marker="o", linewidth=2.2, label=sec, color=col)
    ax.plot(month_labels, [topix_monthly[str(m)] for m in months], marker="s", linewidth=3.0, linestyle="--", color="#111827", label="TOPIX (1306)")
    ax.axhline(0, color="#94a3b8", linewidth=1)
    ax.axvspan(4, 9, color="#fb923c", alpha=0.08, label="夏相場 (5〜10月)")
    ax.set_ylabel("月次平均リターン (%)")
    ax.set_title("月別セクターパフォーマンス推移（主要7セクター vs TOPIX・全期間）", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=5, frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "06_monthly_sector_lines.png", bbox_inches="tight")
    plt.close()

    # Chart 7: NISA High-Dividend Watchlist (5y JPY Total Return & Yield vs 3y CAGR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=180, gridspec_kw={"width_ratios": [1.3, 1]})
    eq5 = nisa_bundle["equity_5y"]
    x_idx = np.arange(len(eq5["dates"]))
    for item in nisa_bundle["items"]:
        vals = eq5["series"].get(item["id"])
        if vals:
            ax1.plot(x_idx, vals, label=item["short_name"], color=item["color"], linewidth=2.2)
    if "topix" in eq5["series"]:
        ax1.plot(x_idx, eq5["series"]["topix"], label="TOPIX (1306)", color="#111827", linewidth=2.4, linestyle="--")
    tick_step = max(1, len(eq5["dates"]) // 8)
    ax1.set_xticks(x_idx[::tick_step])
    ax1.set_xticklabels(eq5["dates"][::tick_step], rotation=30, fontsize=8.5)
    ax1.set_ylabel("円建て累積トータルリターン (5年前=100)")
    ax1.set_title("NISA高配当ウォッチ：直近5年 円建て累積推移 (配当再投資)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    for item in nisa_bundle["items"]:
        if item["cagr_3y"] is not None:
            ax2.scatter(
                item["ttm_yield_pct"], item["cagr_3y"],
                s=max(100, (item["sharpe_3y"] or 0.5) * 180),
                color=item["color"], alpha=0.88, edgecolors="white", linewidth=1.5
            )
            ax2.annotate(
                f"{item['short_name']}\n(Yld:{item['ttm_yield_pct']}%, SR:{item['sharpe_3y']})",
                (item["ttm_yield_pct"], item["cagr_3y"]),
                xytext=(6, 4), textcoords="offset points", fontsize=8
            )
    ax2.set_xlabel("直近12ヶ月 分配利回り (TTM Yield %)")
    ax2.set_ylabel("直近3年 円建て年率CAGR (%)")
    ax2.set_title("分配利回り × 直近3年成長力 (サイズ＝3年Sharpe)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "07_nisa_high_dividend.png")
    plt.close()

    # Chart 8: 3-Window Sector CAGR Comparison (All vs 5y vs 3y)
    ov_all = pd.DataFrame(windows_map["all"]["overview"]).set_index("name")
    ov_5y = pd.DataFrame(windows_map["5y"]["overview"]).set_index("name")
    ov_3y = pd.DataFrame(windows_map["3y"]["overview"]).set_index("name")
    sec_names = [n for n in SECTORS.values() if n in ov_3y.index and n in ov_5y.index and n in ov_all.index]
    comp = pd.DataFrame({
        "全期間": ov_all.loc[sec_names, "CAGR(%)"],
        "直近5年": ov_5y.loc[sec_names, "CAGR(%)"],
        "直近3年": ov_3y.loc[sec_names, "CAGR(%)"],
    }).sort_values("直近3年", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8), dpi=180)
    y = np.arange(len(comp))
    h = 0.26
    ax.barh(y + h, comp["直近3年"], height=h, label="直近3年 CAGR (%)", color="#10b981")
    ax.barh(y, comp["直近5年"], height=h, label="直近5年 CAGR (%)", color="#3b82f6")
    ax.barh(y - h, comp["全期間"], height=h, label="全期間 CAGR (%)", color="#64748b")
    ax.set_yticks(y)
    ax.set_yticklabels(comp.index, fontsize=9.5)
    ax.set_xlabel("年率リターン CAGR (%)")
    ax.set_title("TOPIX-17 セクター別 期間別パフォーマンス比較（全期間 vs 直近5年 vs 直近3年）", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "08_period_comparison_3y_5y.png")
    plt.close()


def build_static_html_report(data: dict):
    def img_b64(name: str) -> str:
        return base64.b64encode((CHART_DIR / name).read_bytes()).decode("ascii")

    imgs = {i: img_b64(fn) for i, fn in [
        (1, "01_monthly_heatmap.png"),
        (2, "02_sell_in_may.png"),
        (3, "03_risk_return_scatter.png"),
        (4, "04_strategy_backtest.png"),
        (5, "05_qlib_lgbm_oos.png"),
        (6, "06_monthly_sector_lines.png"),
        (7, "07_nisa_high_dividend.png"),
        (8, "08_period_comparison_3y_5y.png"),
    ]}

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>日本株 TOPIX-17 & NISA高配当 静的グラフ完全レポート</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 antialiased">
  <div class="max-w-6xl mx-auto px-4 py-8 space-y-8">
    <header class="border-b border-slate-800 pb-4 flex flex-wrap justify-between items-center gap-4">
      <div>
        <h1 class="text-2xl font-bold text-white">日本株 TOPIX-17 &amp; NISA高配当 静的グラフ完全レポート</h1>
        <p class="text-sm text-slate-400">データ期間: {data['meta']['start']} 〜 {data['meta']['end']} | 最終更新: {data['meta']['updated_at']}</p>
      </div>
      <a href="../index.html" class="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white">インタラクティブサイトへ戻る</a>
    </header>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図1. NISA高配当ウォッチ（直近5年 円建て推移 &amp; 利回り×3年CAGR）</h2><img src="data:image/png;base64,{imgs[7]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図2. セクター別 期間別パフォーマンス比較（全期間 vs 直近5年 vs 直近3年）</h2><img src="data:image/png;base64,{imgs[8]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図3. 月別セクターパフォーマンス折れ線グラフ</h2><img src="data:image/png;base64,{imgs[6]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図4. セクター × 月次平均リターン ヒートマップ</h2><img src="data:image/png;base64,{imgs[1]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図5. Sell in May 検証（冬11-4月 vs 夏5-10月）</h2><img src="data:image/png;base64,{imgs[2]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図6. リスク・リターン分布</h2><img src="data:image/png;base64,{imgs[3]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図7. セクター・ローテーション戦略バックテスト</h2><img src="data:image/png;base64,{imgs[4]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図8. Qlib流 Alpha158 × LightGBM OOS &amp; 特徴量重要度</h2><img src="data:image/png;base64,{imgs[5]}" class="w-full rounded-lg"/></div>
  </div>
</body>
</html>"""
    (REPORT_DIR / "jp_sector_qlib_report.html").write_text(html, encoding="utf-8")


def main():
    updated_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M JST")
    print(f"=== JP Stock Sector & NISA High-Dividend Quant Lab ({updated_at}) ===")

    print("Step 1: Fetching raw Yahoo Finance data & cleansing (Total Return)...")
    ohlcv, close_df, vol_df = fetch_and_clean_all()

    print("Step 2-4: Building multi-window analysis (All / 5Y / 3Y)...")
    win_all, overview_df, anom_df, pivot_ret, pivot_ex, topix_monthly, sim_df, tom_df, dow_df, mar_sep_df = build_window_bundle(close_df, "all", "全期間 (2008〜)", None)
    win_5y, ov_5y_df, _, _, _, _, _, _, _, _ = build_window_bundle(close_df, "5y", "直近5年", 5)
    win_3y, ov_3y_df, _, _, _, _, _, _, _, _ = build_window_bundle(close_df, "3y", "直近3年", 3)

    windows_map = {"all": win_all, "5y": win_5y, "3y": win_3y}

    overview_df.to_csv(PROC_DIR / "sector_overview.csv", index=False, encoding="utf-8-sig")
    ov_5y_df.to_csv(PROC_DIR / "sector_overview_5y.csv", index=False, encoding="utf-8-sig")
    ov_3y_df.to_csv(PROC_DIR / "sector_overview_3y.csv", index=False, encoding="utf-8-sig")
    anom_df.to_csv(PROC_DIR / "monthly_anomalies.csv", index=False, encoding="utf-8-sig")
    pivot_ret.to_csv(PROC_DIR / "monthly_return_matrix.csv", encoding="utf-8-sig")
    pivot_ex.to_csv(PROC_DIR / "monthly_excess_matrix.csv", encoding="utf-8-sig")
    sim_df.to_csv(PROC_DIR / "sell_in_may.csv", index=False, encoding="utf-8-sig")
    tom_df.to_csv(PROC_DIR / "turn_of_month.csv", index=False, encoding="utf-8-sig")
    dow_df.to_csv(PROC_DIR / "day_of_week.csv", index=False, encoding="utf-8-sig")
    mar_sep_df.to_csv(PROC_DIR / "mar_sep_dividend.csv", index=False, encoding="utf-8-sig")

    print("Step 5: Rule-based sector rotation backtests...")
    bt_df, eq_df = run_rule_backtests(close_df)
    bt_df.to_csv(PROC_DIR / "strategy_backtests.csv", index=False, encoding="utf-8-sig")
    eq_df.to_csv(PROC_DIR / "strategy_equity_curves.csv", encoding="utf-8-sig")

    print("Step 6: Qlib-style Alpha158 + Walk-Forward LightGBM...")
    lgbm_summary, pred_df, imp_mean, oos_eq = run_qlib_style_lgbm(ohlcv, close_df)
    oos_eq.to_csv(PROC_DIR / "lgbm_oos_equity.csv", encoding="utf-8-sig")

    nisa_bundle, nisa_df = analyze_nisa_watchlist(ohlcv, close_df)

    print("Step 7: Generating 8 high-DPI charts...")
    generate_charts(overview_df, pivot_ret, topix_monthly, sim_df, eq_df, oos_eq, imp_mean, windows_map, nisa_bundle)

    eq_dates = [str(d.date())[:7] for d in eq_df.index]
    eq_pick = [
        "Benchmark: TOPIX (1306)", "Benchmark: 日経225 (1321)", "17セクター均等(毎月リバランス)",
        "季節ローテーション(冬シクリカル/夏ディフェンシブ)", "低ボラティリティ (60日Vol下位3)",
        "モメンタム 3M Top3", "クラシックモメンタム (12M-1M) Top3", "モメンタム 1M Top3",
    ]

    web_payload = {
        "meta": {
            "start": str(close_df.index.min().date()),
            "end": str(close_df.index.max().date()),
            "n_tickers": len(ohlcv),
            "updated_at": updated_at,
            "fdr_sig_count": win_all["fdr_sig_count"],
            "total_month_sector_pairs": win_all["total_pairs"],
        },
        # Multi-window bundles (all / 5y / 3y)
        "windows": windows_map,
        # Top-level compatibility aliases (all period)
        "topix_monthly": win_all["topix_monthly"],
        "monthly_matrix": win_all["monthly_matrix"],
        "monthly_excess_matrix": win_all["monthly_excess_matrix"],
        "robust_pos": win_all["robust_pos"],
        "robust_ex_pos": win_all["robust_ex_pos"],
        "robust_ex_neg": win_all["robust_ex_neg"],
        "overview": win_all["overview"],
        "sell_in_may": win_all["sell_in_may"],
        "turn_of_month": win_all["turn_of_month"],
        "day_of_week": win_all["day_of_week"],
        "mar_sep_dividend": win_all["mar_sep_dividend"],
        # Backtest & LGBM
        "backtests": bt_df.to_dict(orient="records"),
        "equity_curves": {
            "dates": eq_dates,
            "series": {k: [round(float(v), 1) for v in eq_df[k].values] for k in eq_pick if k in eq_df.columns},
        },
        "lgbm": lgbm_summary,
        "lgbm_equity": {
            "dates": [str(d.date())[:7] for d in oos_eq.index],
            "series": {k: [round(float(v), 1) for v in oos_eq[k].values] for k in oos_eq.columns},
        },
        # NISA High-Dividend Watchlist
        "nisa_watch": nisa_bundle,
    }

    web_payload_clean = sanitize_json(web_payload)
    payload_str = json.dumps(web_payload_clean, ensure_ascii=False, indent=2, allow_nan=False)
    (PROC_DIR / "web_payload.json").write_text(payload_str, encoding="utf-8")
    (PROC_DIR / "web_payload.js").write_text(f"window.__QUANT_DATA__ = {payload_str};\n", encoding="utf-8")
    (PROC_DIR / "nisa_watch.json").write_text(json.dumps(sanitize_json(nisa_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (PROC_DIR / "lgbm_summary.json").write_text(json.dumps(sanitize_json(lgbm_summary), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    dashboard_data = sanitize_json({
        **web_payload_clean,
        "monthly_anomalies": anom_df.to_dict(orient="records"),
    })
    (PROC_DIR / "dashboard_data.json").write_text(json.dumps(dashboard_data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    build_static_html_report(web_payload_clean)

    report_lines = [
        "# 日本株 TOPIX-17 セクター別アノマリー & NISA高配当ウォッチ確定レポート",
        f"- データ期間: {close_df.index.min().date()} 〜 {close_df.index.max().date()}",
        f"- 最終更新: {updated_at}",
        f"- 対象: TOPIX-17 業種別ETF (17銘柄) + ベンチマーク4銘柄 + NISA高配当ウォッチ7銘柄 (為替 USD/JPY={nisa_bundle['fx']['latest_usdjpy']})",
        "",
        "## 1. NISA 高配当ウォッチ（円建てトータルリターン・直近3年/5年・分配利回り）",
        nisa_df[["ticker", "short_name", "market", "fee_fund", "ttm_yield_pct", "div_cagr_3y_pct", "cagr_3y", "sharpe_3y", "mdd_3y", "cagr_5y", "sharpe_5y", "mdd_5y"]].to_markdown(index=False),
        "",
        "## 2. 期間別セクター概況：直近3年（シャープレシオ順）",
        ov_3y_df.sort_values("Sharpe", ascending=False).to_markdown(index=False),
        "",
        "## 3. 期間別セクター概況：直近5年（シャープレシオ順）",
        ov_5y_df.sort_values("Sharpe", ascending=False).to_markdown(index=False),
        "",
        "## 4. 全期間セクター別パフォーマンス概況（シャープレシオ順）",
        overview_df.sort_values("Sharpe", ascending=False).to_markdown(index=False),
        "",
        "## 5. Sell in May（冬11〜4月 vs 夏5〜10月・全期間）",
        sim_df.to_markdown(index=False),
        "",
        "## 6. セクター・ローテーション戦略バックテスト（片道コスト0.1%控除）",
        bt_df.to_markdown(index=False),
    ]
    (REPORT_DIR / "report_clean.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("ALL DONE! Multi-window (all/5y/3y), NISA high-dividend watch, 8 charts, reports & strict JSON updated.")


if __name__ == "__main__":
    main()
