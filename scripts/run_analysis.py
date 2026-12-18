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
            if len(rm) < 1:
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
        # Include 1 extra month so pct_change() covers exact N years (12 months for 1y)
        start_cut = end_dt - pd.DateOffset(years=years, months=1)
        sub_df = close_df[close_df.index >= start_cut].copy()
        split_year = int((end_dt - pd.DateOffset(years=max(1, years // 2))).year)
    else:
        sub_df = close_df.copy()
        split_year = 2016

    ov_df = analyze_sector_overview(sub_df)
    anom_df, pivot_ret, pivot_ex, topix_monthly = analyze_monthly_anomalies(sub_df, split_year=split_year)
    sim_df, tom_df, dow_df, mar_sep_df = analyze_calendar_anomalies(sub_df)

    pivot_ret = pivot_ret.reindex(columns=range(1, 13))
    pivot_ex = pivot_ex.reindex(columns=range(1, 13))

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
    elif years == 1:
        # 1-year window: show strongest / weakest actual months in the past 12 months
        robust_pos = anom_df[anom_df["mean_ret_pct"] > 3.0].sort_values("mean_ret_pct", ascending=False)
        robust_ex_pos = anom_df[anom_df["excess_pct"] > 2.0].sort_values("excess_pct", ascending=False)
        robust_ex_neg = anom_df[anom_df["excess_pct"] < -2.0].sort_values("excess_pct", ascending=True)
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
            {"sector": idx, **{str(m): (float(pivot_ret.loc[idx, m]) if pd.notna(pivot_ret.loc[idx, m]) else 0.0) for m in range(1, 13)}}
            for idx in pivot_ret.index
        ],
        "monthly_excess_matrix": [
            {"sector": idx, **{str(m): (float(pivot_ex.loc[idx, m]) if pd.notna(pivot_ex.loc[idx, m]) else 0.0) for m in range(1, 13)}}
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
    """NISA高配当ウォッチ7銘柄（＋TOPIX比較）の円建て1年/3年/5年/全期間・分配利回り・増配推移・月別買い場を算出"""
    print("Step 6.5: Fetching & analyzing NISA High-Dividend Watchlist (JPY Total Return)...")
    fx_df = clean_etf_history("USDJPY=X", save_raw=True)
    fx_close = fx_df["close"].sort_index()
    latest_fx = round(float(fx_close.iloc[-1]), 2)
    fx_1y_ago = float(fx_close[fx_close.index >= fx_close.index.max() - pd.DateOffset(years=1)].iloc[0])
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

        if t not in ohlcv_existing:
            qdf = df.reset_index().rename(columns={"Date": "date"})
            qdf["date"] = pd.to_datetime(qdf["date"]).dt.strftime("%Y-%m-%d")
            sym = t.replace(".T", "")
            qdf[["date", "open", "high", "low", "close", "volume", "factor"]].to_csv(
                QLIB_CSV_DIR / f"NISA_{sym}.csv", index=False
            )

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
    equity_1y = build_equity(eq_map, 1)

    rows = []
    monthly_5y_list = []
    monthly_3y_list = []
    monthly_1y_list = []
    topix_m_ret = topix_series.resample("ME").last().pct_change().dropna()
    topix_m_5y = topix_m_ret[topix_m_ret.index >= end_dt - pd.DateOffset(years=5)]
    topix_m_3y = topix_m_ret[topix_m_ret.index >= end_dt - pd.DateOffset(years=3)]
    topix_m_1y = topix_m_ret[topix_m_ret.index >= end_dt - pd.DateOffset(years=1)]

    for item in NISA_WATCHLIST:
        t = item["ticker"]
        if item["id"] not in nisa_tr_jpy:
            continue
        df = nisa_dfs[t]
        jpy_s = nisa_tr_jpy[item["id"]].dropna()
        m_jpy = jpy_s.resample("ME").last().pct_change().dropna()

        m_5y = m_jpy[m_jpy.index >= end_dt - pd.DateOffset(years=5)]
        m_3y = m_jpy[m_jpy.index >= end_dt - pd.DateOffset(years=3)]
        m_1y = m_jpy[m_jpy.index >= end_dt - pd.DateOffset(years=1)]

        met_all = calc_perf_metrics(m_jpy, 12)
        met_5y = calc_perf_metrics(m_5y, 12)
        met_3y = calc_perf_metrics(m_3y, 12)
        met_1y = calc_perf_metrics(m_1y, 12)

        usd_cagr_1y = None
        usd_cagr_3y = None
        usd_cagr_5y = None
        if nisa_tr_usd[item["id"]] is not None:
            m_usd = nisa_tr_usd[item["id"]].resample("ME").last().pct_change().dropna()
            usd_cagr_5y = calc_perf_metrics(m_usd[m_usd.index >= end_dt - pd.DateOffset(years=5)], 12).get("CAGR(%)")
            usd_cagr_3y = calc_perf_metrics(m_usd[m_usd.index >= end_dt - pd.DateOffset(years=3)], 12).get("CAGR(%)")
            usd_cagr_1y = calc_perf_metrics(m_usd[m_usd.index >= end_dt - pd.DateOffset(years=1)], 12).get("CAGR(%)")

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
            if -40.0 <= raw_cagr <= 60.0:
                div_cagr_3y = round(float(raw_cagr), 2)

        ann_div = df["div_split"].resample("YE").sum()
        ann_div_dict = {str(d.year): round(float(v), 2) for d, v in ann_div.items() if v > 0 and d.year >= 2020}

        m_avg_5y = {str(m): round(float(m_5y[m_5y.index.month == m].mean() * 100), 2) if len(m_5y[m_5y.index.month == m]) else 0.0 for m in range(1, 13)}
        m_avg_3y = {str(m): round(float(m_3y[m_3y.index.month == m].mean() * 100), 2) if len(m_3y[m_3y.index.month == m]) else 0.0 for m in range(1, 13)}
        m_avg_1y = {str(m): round(float(m_1y[m_1y.index.month == m].mean() * 100), 2) if len(m_1y[m_1y.index.month == m]) else 0.0 for m in range(1, 13)}

        sorted_m5 = sorted(m_avg_5y.items(), key=lambda kv: kv[1])
        dip_months = [int(kv[0]) for kv in sorted_m5[:2]]
        strong_months = [int(kv[0]) for kv in sorted_m5[-2:]][::-1]

        monthly_5y_list.append({"id": item["id"], "name": item["short_name"], "color": item["color"], **m_avg_5y})
        monthly_3y_list.append({"id": item["id"], "name": item["short_name"], "color": item["color"], **m_avg_3y})
        monthly_1y_list.append({"id": item["id"], "name": item["short_name"], "color": item["color"], **m_avg_1y})

        rows.append({
            **item,
            "start": str(jpy_s.index.min().date()),
            "end": str(jpy_s.index.max().date()),
            "latest_price": round(last_price, 2),
            "ttm_yield_pct": ttm_yield,
            "div_cagr_3y_pct": div_cagr_3y,
            "annual_divs": ann_div_dict,
            "cagr_1y": met_1y.get("CAGR(%)"),
            "vol_1y": met_1y.get("Vol(%)"),
            "sharpe_1y": met_1y.get("Sharpe"),
            "mdd_1y": met_1y.get("MaxDD(%)"),
            "win_1y": met_1y.get("WinRate(%)"),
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
            "usd_cagr_1y": usd_cagr_1y,
            "usd_cagr_3y": usd_cagr_3y,
            "usd_cagr_5y": usd_cagr_5y,
            "dip_months_5y": dip_months,
            "strong_months_5y": strong_months,
        })

    flat_cols = [
        "ticker", "short_name", "market", "fee_fund", "fee_etf", "payout_months", "rakuten_ok",
        "ttm_yield_pct", "div_cagr_3y_pct",
        "cagr_1y", "sharpe_1y", "mdd_1y",
        "cagr_3y", "vol_3y", "sharpe_3y", "mdd_3y",
        "cagr_5y", "vol_5y", "sharpe_5y", "mdd_5y",
        "usd_cagr_1y", "usd_cagr_3y", "usd_cagr_5y",
    ]
    nisa_df = pd.DataFrame(rows)
    nisa_df[flat_cols].to_csv(PROC_DIR / "nisa_high_dividend.csv", index=False, encoding="utf-8-sig")

    nisa_bundle = {
        "fx": {
            "latest_usdjpy": latest_fx,
            "usdjpy_1y_chg_pct": round((latest_fx / fx_1y_ago - 1) * 100, 1),
            "usdjpy_3y_chg_pct": round((latest_fx / fx_3y_ago - 1) * 100, 1),
            "usdjpy_5y_chg_pct": round((latest_fx / fx_5y_ago - 1) * 100, 1),
        },
        "topix_ref": {
            "1y": calc_perf_metrics(topix_m_1y, 12),
            "3y": calc_perf_metrics(topix_m_3y, 12),
            "5y": calc_perf_metrics(topix_m_5y, 12),
            "monthly_5y": {str(m): round(float(topix_m_5y[topix_m_5y.index.month == m].mean() * 100), 2) if len(topix_m_5y[topix_m_5y.index.month == m]) else 0.0 for m in range(1, 13)},
            "monthly_3y": {str(m): round(float(topix_m_3y[topix_m_3y.index.month == m].mean() * 100), 2) if len(topix_m_3y[topix_m_3y.index.month == m]) else 0.0 for m in range(1, 13)},
            "monthly_1y": {str(m): round(float(topix_m_1y[topix_m_1y.index.month == m].mean() * 100), 2) if len(topix_m_1y[topix_m_1y.index.month == m]) else 0.0 for m in range(1, 13)},
        },
        "items": rows,
        "equity_5y": equity_5y,
        "equity_3y": equity_3y,
        "equity_1y": equity_1y,
        "monthly_5y": monthly_5y_list,
        "monthly_3y": monthly_3y_list,
        "monthly_1y": monthly_1y_list,
    }
    return nisa_bundle, nisa_df, nisa_tr_jpy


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
        "Latest_Date": str(close_df.index.max().date()),
        "Latest_Signals": latest_signals.to_dict(orient="records"),
    }
    return summary, pred_df, imp_mean, oos_eq


def run_future_forecast(close_df: pd.DataFrame, nisa_tr_jpy: dict, n_sims: int = 5000):
    """過去15〜18年の蓄積データから、季節ブートストラップ × 5,000回モンテカルロで半年後・1年後をシミュレーション"""
    print("Step 6.7: Running 6M/12M probabilistic future forecast (Seasonal Bootstrap Monte Carlo)...")
    rng = np.random.default_rng(42)

    targets = [
        ("1306.T", "市場平均 TOPIX (1306)", "指数", "#f8fafc", close_df["1306.T"]),
        ("1321.T", "日経平均 225 (1321)", "指数", "#60a5fa", close_df["1321.T"]),
        ("1489.T", "日経高配当50 (1489)", "高配当", "#10b981", close_df["1489.T"]),
    ]
    if "schd_jpy" in nisa_tr_jpy:
        targets.append(("SCHD_JPY", "米国高配当 SCHD (円換算)", "高配当", "#3b82f6", nisa_tr_jpy["schd_jpy"]))
    if "1343.T" in close_df.columns:
        targets.append(("1343.T", "東証REIT指数 (1343)", "指数", "#a78bfa", close_df["1343.T"]))
    for t, sec_name in SECTORS.items():
        if t in close_df.columns:
            targets.append((t, f"{sec_name} ({t.split('.')[0]})", SECTOR_CATEGORIES.get(t, "業種"), "#34d399", close_df[t]))

    end_dt = close_df.index.max()
    # Future 12 monthly labels starting next month
    base_ym = pd.Timestamp(year=end_dt.year, month=end_dt.month, day=1)
    future_months_ts = [base_ym + pd.DateOffset(months=k) for k in range(1, 13)]
    future_dates = [ts.strftime("%Y-%m") for ts in future_months_ts]
    future_month_nums = [ts.month for ts in future_months_ts]

    series_map = {}
    summary_rows = []

    for key, label, cat, color, raw_s in targets:
        s = raw_s.dropna()
        m_price = s.resample("ME").last().dropna()
        m_ret = m_price.pct_change().dropna()
        if len(m_ret) < 36:
            continue

        # Historical last 12 months normalized so current (latest point) = 100.0
        hist_tail = m_price.tail(13)
        hist_dates = [d.strftime("%Y-%m") for d in hist_tail.index]
        cur_val = float(hist_tail.iloc[-1])
        hist_vals = [round(float(v / cur_val * 100.0), 1) for v in hist_tail.values]

        # Shrinkage drift: blend long-term monthly mean (75%) + recent 5y monthly mean (25%)
        # Cap excessive recent drift to avoid unrealistic straight-line extrapolation
        ret_5y = m_ret.tail(60)
        lt_mean = float(m_ret.mean())
        r5_mean = float(ret_5y.mean())
        drift_adj = float(np.clip((r5_mean - lt_mean) * 0.25, -0.006, 0.006))

        # Group historical returns by calendar month
        by_month = {}
        all_arr = m_ret.values
        for m in range(1, 13):
            arr = m_ret[m_ret.index.month == m].values
            by_month[m] = arr if len(arr) >= 5 else all_arr

        # Run 5,000 seasonal bootstrap paths (12 steps)
        paths = np.ones((n_sims, 13), dtype=float) * 100.0
        seasonal_line = [100.0]
        for step, m_num in enumerate(future_month_nums, start=1):
            pool = by_month[m_num]
            sampled = rng.choice(pool, size=n_sims, replace=True) + drift_adj
            sampled = np.clip(sampled, -0.35, 0.35)
            paths[:, step] = paths[:, step - 1] * (1.0 + sampled)
            seasonal_line.append(round(seasonal_line[-1] * (1.0 + float(np.mean(pool)) + drift_adj), 1))

        # Percentiles at each step (step 1..12)
        p10 = [round(float(v), 1) for v in np.percentile(paths[:, 1:], 10, axis=0)]
        p25 = [round(float(v), 1) for v in np.percentile(paths[:, 1:], 25, axis=0)]
        p50 = [round(float(v), 1) for v in np.percentile(paths[:, 1:], 50, axis=0)]
        p75 = [round(float(v), 1) for v in np.percentile(paths[:, 1:], 75, axis=0)]
        p90 = [round(float(v), 1) for v in np.percentile(paths[:, 1:], 90, axis=0)]

        prob_up_6m = round(float((paths[:, 6] > 100.0).mean() * 100.0), 1)
        prob_up_12m = round(float((paths[:, 12] > 100.0).mean() * 100.0), 1)
        med_6m_pct = round(p50[5] - 100.0, 1)
        med_12m_pct = round(p50[11] - 100.0, 1)

        series_map[key] = {
            "key": key,
            "label": label,
            "category": cat,
            "color": color,
            "n_months_history": int(len(m_ret)),
            "hist_dates": hist_dates,
            "hist_vals": hist_vals,
            "future_dates": future_dates,
            "p10": p10,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p90": p90,
            "seasonal_avg": seasonal_line[1:],
            "summary_6m": {
                "date": future_dates[5],
                "p10": p10[5], "p25": p25[5], "p50": p50[5], "p75": p75[5], "p90": p90[5],
                "med_ret_pct": med_6m_pct, "prob_up_pct": prob_up_6m,
            },
            "summary_12m": {
                "date": future_dates[11],
                "p10": p10[11], "p25": p25[11], "p50": p50[11], "p75": p75[11], "p90": p90[11],
                "med_ret_pct": med_12m_pct, "prob_up_pct": prob_up_12m,
            },
        }
        summary_rows.append({
            "key": key,
            "label": label,
            "category": cat,
            "n_years": round(len(m_ret) / 12.0, 1),
            "m6_med_pct": med_6m_pct,
            "m6_p25_pct": round(p25[5] - 100.0, 1),
            "m6_p75_pct": round(p75[5] - 100.0, 1),
            "m6_prob_up": prob_up_6m,
            "m12_med_pct": med_12m_pct,
            "m12_p25_pct": round(p25[11] - 100.0, 1),
            "m12_p75_pct": round(p75[11] - 100.0, 1),
            "m12_p10_pct": round(p10[11] - 100.0, 1),
            "m12_p90_pct": round(p90[11] - 100.0, 1),
            "m12_prob_up": prob_up_12m,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("m12_med_pct", ascending=False)
    summary_df.to_csv(PROC_DIR / "forecast_summary.csv", index=False, encoding="utf-8-sig")

    return {
        "as_of": str(end_dt.date()),
        "n_sims": n_sims,
        "method": "過去15〜18年の同月リターン分布＋直近5年トレンド縮小ブレンド（5,000回モンテカルロ）",
        "future_dates": future_dates,
        "default_key": "1306.T",
        "ranking": summary_df.to_dict(orient="records"),
        "series": series_map,
    }, summary_df


ZODIAC_INFO = [
    {"idx": 0,  "kanji": "子", "yomi": "ね",     "proverb": "子繁栄（繁栄の年）",     "stance": "強気", "years_hint": "2008, 2020"},
    {"idx": 1,  "kanji": "丑", "yomi": "うし",   "proverb": "丑つまずき（調整注意）", "stance": "弱気", "years_hint": "2009, 2021"},
    {"idx": 2,  "kanji": "寅", "yomi": "とら",   "proverb": "寅千里を走る（急騰/波乱）","stance": "中立", "years_hint": "2010, 2022"},
    {"idx": 3,  "kanji": "卯", "yomi": "う",     "proverb": "卯跳ねる（上昇しやすい）","stance": "強気", "years_hint": "2011, 2023"},
    {"idx": 4,  "kanji": "辰", "yomi": "たつ",   "proverb": "辰巳天井（高値をつけやすい）","stance": "強気", "years_hint": "2012, 2024"},
    {"idx": 5,  "kanji": "巳", "yomi": "み",     "proverb": "辰巳天井（高値圏）",     "stance": "強気", "years_hint": "2013, 2025"},
    {"idx": 6,  "kanji": "午", "yomi": "うま",   "proverb": "午尻下がり（後半失速に注意）","stance": "弱気", "years_hint": "2014, 2026"},
    {"idx": 7,  "kanji": "未", "yomi": "ひつじ", "proverb": "未辛抱（辛抱・横ばいの年）","stance": "弱気", "years_hint": "2015, 2027"},
    {"idx": 8,  "kanji": "申", "yomi": "さる",   "proverb": "申酉騒ぐ（値動き大）",   "stance": "中立", "years_hint": "2016, 2028"},
    {"idx": 9,  "kanji": "酉", "yomi": "とり",   "proverb": "申酉騒ぐ（活発な相場）", "stance": "中立", "years_hint": "2017, 2029"},
    {"idx": 10, "kanji": "戌", "yomi": "いぬ",   "proverb": "戌笑い（上昇して笑顔）", "stance": "強気", "years_hint": "2018, 2030"},
    {"idx": 11, "kanji": "亥", "yomi": "い",     "proverb": "亥固まる（地盤固め）",   "stance": "強気", "years_hint": "2019, 2031"},
]


def year_to_zodiac_idx(year: int) -> int:
    # 2020 is 子 (0), 2026 is 午 (6), 2027 is 未 (7)
    return (year - 2020) % 12


def analyze_zodiac_cycle(close_df: pd.DataFrame):
    """日経平均 62年超（1965〜2026・干支5周超）＋TOPIX-17業種による干支（十二支）12年サイクル分析＆シミュレーション"""
    print("Step 6.8: Fetching Nikkei 225 long history (1965-) & running 12-year Zodiac cycle analysis...")
    t_n225 = yf.Ticker("^N225")
    raw_n225 = t_n225.history(period="max", auto_adjust=False)
    if raw_n225.index.tz is not None:
        raw_n225.index = raw_n225.index.tz_localize(None)
    raw_n225 = raw_n225[~raw_n225.index.duplicated(keep="last")].sort_index()
    raw_out = raw_n225.reset_index().rename(columns={"Date": "date"})
    raw_out["date"] = pd.to_datetime(raw_out["date"]).dt.strftime("%Y-%m-%d")
    raw_out.to_csv(RAW_DIR / "RAW_N225_LONG.csv", index=False)

    n225_close = raw_n225["Close"].dropna()
    # Annual return per calendar year (using first trading day close for 1965, prior year-end close thereafter)
    y_last = n225_close.resample("YE").last()
    y_ret_map = {}
    years_all = sorted(n225_close.index.year.unique())
    prev_end = None
    for yr in years_all:
        sub = n225_close[n225_close.index.year == yr]
        if len(sub) < 10:
            continue
        start_px = prev_end if prev_end is not None else float(sub.iloc[0])
        end_px = float(sub.iloc[-1])
        y_ret_map[int(yr)] = (end_px / start_px) - 1.0
        prev_end = end_px

    cur_year = int(n225_close.index.max().year)
    next_year = cur_year + 1
    cur_z_idx = year_to_zodiac_idx(cur_year)
    next_z_idx = year_to_zodiac_idx(next_year)

    # 12 Zodiac stats over 62 years
    z_rows = []
    for z in ZODIAC_INFO:
        idx = z["idx"]
        yrs = [yr for yr in sorted(y_ret_map.keys()) if year_to_zodiac_idx(yr) == idx]
        rets = [y_ret_map[yr] * 100.0 for yr in yrs]
        mean_r = round(float(np.mean(rets)), 2) if rets else 0.0
        med_r = round(float(np.median(rets)), 2) if rets else 0.0
        win_r = round(float(np.mean([r > 0 for r in rets]) * 100.0), 1) if rets else 0.0
        best_i = int(np.argmax(rets)) if rets else 0
        worst_i = int(np.argmin(rets)) if rets else 0
        # Check proverb consistency
        if z["stance"] == "強気":
            match_txt = "格言どおり強め" if mean_r >= 8.0 else ("やや控えめ" if mean_r >= 0 else "格言と逆")
        elif z["stance"] == "弱気":
            match_txt = "格言どおり弱め" if mean_r <= 5.0 else "実は強かった"
        else:
            match_txt = "波乱・メリハリ" if (max(rets) - min(rets)) >= 40 else "平均的"

        z_rows.append({
            **z,
            "is_current": idx == cur_z_idx,
            "is_next": idx == next_z_idx,
            "n_years": len(yrs),
            "years_list": yrs,
            "mean_ret_pct": mean_r,
            "median_ret_pct": med_r,
            "win_rate_pct": win_r,
            "best_year": f"{yrs[best_i]}年 ({rets[best_i]:+.1f}%)" if yrs else "-",
            "worst_year": f"{yrs[worst_i]}年 ({rets[worst_i]:+.1f}%)" if yrs else "-",
            "proverb_verdict": match_txt,
        })

    z_df = pd.DataFrame(z_rows)
    z_df.to_csv(PROC_DIR / "zodiac_summary.csv", index=False, encoding="utf-8-sig")

    # 62-year Zodiac Cycle Simulation (1965 -> 2026, 100万円 start)
    sim_years = sorted(y_ret_map.keys())
    weak_z = {1, 6, 7}       # 丑(つまずき)・午(尻下がり)・未(辛抱)
    strong_z = {0, 3, 4, 5, 10, 11}  # 子・卯・辰・巳・戌・亥
    # Top 6 historically strongest zodiacs (excluding proverb bias, purely historical)
    # Use fixed proverb rules (no lookahead!) so simulation is honest
    curves = {
        "buy_hold": [100.0],
        "avoid_weak3": [100.0],
        "half_uma_hitsuji": [100.0],
        "strong6_only": [100.0],
    }
    strat_rets = {k: [] for k in curves.keys()}

    for yr in sim_years:
        r = y_ret_map[yr]
        zi = year_to_zodiac_idx(yr)
        r_bh = r
        r_av = 0.0 if zi in weak_z else r
        r_half = 0.5 * r if zi in {6, 7} else r
        r_st = r if zi in strong_z else 0.0
        for k, rv in [("buy_hold", r_bh), ("avoid_weak3", r_av), ("half_uma_hitsuji", r_half), ("strong6_only", r_st)]:
            strat_rets[k].append(rv)
            curves[k].append(round(curves[k][-1] * (1.0 + rv), 1))

    sim_labels = {
        "buy_hold": "日経平均ずっと保有（全干支）",
        "avoid_weak3": "弱気3干支(丑・午・未)だけ現金退避",
        "half_uma_hitsuji": "午年・未年だけ投資を半分に縮小",
        "strong6_only": "強気6干支(子卯辰巳戌亥)だけ投資",
    }
    sim_metrics = []
    for k, name in sim_labels.items():
        s_yr = pd.Series(strat_rets[k], index=sim_years)
        m = calc_perf_metrics(s_yr, periods_per_year=1)
        sim_metrics.append({
            "key": k,
            "name": name,
            "final_man": curves[k][-1],
            "cagr_pct": m.get("CAGR(%)"),
            "vol_pct": m.get("Vol(%)"),
            "sharpe": m.get("Sharpe"),
            "mdd_pct": m.get("MaxDD(%)"),
            "win_rate_pct": m.get("WinRate(%)"),
        })

    # Next year's zodiac (2027 = 未年) intra-year monthly trajectory across all past 未 years
    next_z_years = [yr for yr in sim_years if year_to_zodiac_idx(yr) == next_z_idx]
    m_n225 = n225_close.resample("ME").last()
    next_z_paths = {}
    avg_accum = {m: [] for m in range(1, 13)}
    for yr in next_z_years:
        # Start from previous Dec close
        prev_dec = m_n225[m_n225.index.year == yr - 1]
        cur_ms = m_n225[m_n225.index.year == yr]
        if cur_ms.empty:
            continue
        base_px = float(prev_dec.iloc[-1]) if not prev_dec.empty else float(n225_close[n225_close.index.year == yr].iloc[0])
        pts = []
        for m in range(1, 13):
            sub_m = cur_ms[cur_ms.index.month == m]
            if not sub_m.empty:
                val = round(float(sub_m.iloc[-1] / base_px * 100.0), 1)
                pts.append(val)
                avg_accum[m].append(val)
            else:
                pts.append(None)
        next_z_paths[str(yr)] = pts
    next_z_avg_path = [round(float(np.mean(avg_accum[m])), 1) if avg_accum[m] else 100.0 for m in range(1, 13)]

    # TOPIX-17 Sector performance during the last Next-Zodiac year (2015 未年) and Current-Zodiac years (2014 & 2026 午年)
    sec_yr_last = close_df.resample("YE").last()
    sec_yr_ret = sec_yr_last.pct_change()
    last_next_z_yr = next_z_years[-1] if next_z_years else 2015
    prev_cur_z_yrs = [yr for yr in sec_yr_ret.index.year if year_to_zodiac_idx(int(yr)) == cur_z_idx]

    sector_next_z_rank = []
    for t, sec_name in [("1306.T", "市場平均 TOPIX")] + list(SECTORS.items()):
        if t not in sec_yr_ret.columns:
            continue
        s = sec_yr_ret[t]
        r_last_next = s[s.index.year == last_next_z_yr]
        r_cur_vals = s[s.index.year.isin(prev_cur_z_yrs)].dropna()
        sector_next_z_rank.append({
            "ticker": t.split(".")[0],
            "sector": sec_name,
            "last_next_z_year": int(last_next_z_yr),
            "last_next_z_ret_pct": round(float(r_last_next.iloc[0] * 100.0), 1) if len(r_last_next) and pd.notna(r_last_next.iloc[0]) else None,
            "cur_z_avg_pct": round(float(r_cur_vals.mean() * 100.0), 1) if len(r_cur_vals) else None,
        })
    sector_next_z_rank = sorted(
        [x for x in sector_next_z_rank if x["last_next_z_ret_pct"] is not None],
        key=lambda x: x["last_next_z_ret_pct"],
        reverse=True,
    )

    return {
        "n225_start": str(n225_close.index.min().date()),
        "n225_end": str(n225_close.index.max().date()),
        "n_years_total": len(sim_years),
        "current_year": cur_year,
        "current_zodiac": ZODIAC_INFO[cur_z_idx],
        "next_year": next_year,
        "next_zodiac": ZODIAC_INFO[next_z_idx],
        "zodiac_stats": z_rows,
        "simulation": {
            "years": [sim_years[0] - 1] + sim_years,
            "curves": curves,
            "metrics": sim_metrics,
        },
        "next_zodiac_intrayear": {
            "zodiac": ZODIAC_INFO[next_z_idx]["kanji"],
            "years": next_z_years,
            "paths": next_z_paths,
            "avg_path": next_z_avg_path,
        },
        "sector_last_next_zodiac": sector_next_z_rank,
    }, z_df


INTRADAY_TARGETS = [
    {"ticker": "1306.T", "label": "市場平均 TOPIX (1306)", "short": "TOPIX", "group": "指数", "color": "#f8fafc", "has_5m": True},
    {"ticker": "1321.T", "label": "日経平均 225 (1321)", "short": "日経225", "group": "指数", "color": "#3b82f6", "has_5m": True},
    {"ticker": "1489.T", "label": "日経高配当50 (1489)", "short": "高配当50", "group": "指数", "color": "#10b981", "has_5m": True},
    {"ticker": "^N225",  "label": "日経平均 現物指数",    "short": "日経現物", "group": "指数", "color": "#f59e0b", "has_5m": True},
    {"ticker": "1617.T", "label": "食品 (1617)",           "short": "食品", "group": "業種", "color": "#22c55e", "has_5m": False},
    {"ticker": "1618.T", "label": "エネルギー資源 (1618)", "short": "エネルギー資源", "group": "業種", "color": "#f97316", "has_5m": False},
    {"ticker": "1619.T", "label": "建設・資材 (1619)",     "short": "建設・資材", "group": "業種", "color": "#84cc16", "has_5m": False},
    {"ticker": "1620.T", "label": "素材・化学 (1620)",     "short": "素材・化学", "group": "業種", "color": "#14b8a6", "has_5m": False},
    {"ticker": "1621.T", "label": "医薬品 (1621)",         "short": "医薬品", "group": "業種", "color": "#38bdf8", "has_5m": False},
    {"ticker": "1622.T", "label": "自動車・輸送機 (1622)", "short": "自動車・輸送機", "group": "業種", "color": "#6366f1", "has_5m": False},
    {"ticker": "1623.T", "label": "鉄鋼・非鉄 (1623)",     "short": "鉄鋼・非鉄", "group": "業種", "color": "#ef4444", "has_5m": False},
    {"ticker": "1624.T", "label": "機械 (1624)",           "short": "機械", "group": "業種", "color": "#06b6d4", "has_5m": False},
    {"ticker": "1625.T", "label": "電機・精密 (1625)",     "short": "電機・精密", "group": "業種", "color": "#3b82f6", "has_5m": False},
    {"ticker": "1626.T", "label": "情報通信・サービス (1626)", "short": "情報通信・サービス", "group": "業種", "color": "#f59e0b", "has_5m": False},
    {"ticker": "1627.T", "label": "電力・ガス (1627)",     "short": "電力・ガス", "group": "業種", "color": "#64748b", "has_5m": False},
    {"ticker": "1628.T", "label": "運輸・物流 (1628)",     "short": "運輸・物流", "group": "業種", "color": "#94a3b8", "has_5m": False},
    {"ticker": "1629.T", "label": "商社・卸売 (1629)",     "short": "商社・卸売", "group": "業種", "color": "#10b981", "has_5m": False},
    {"ticker": "1630.T", "label": "小売 (1630)",           "short": "小売", "group": "業種", "color": "#ec4899", "has_5m": False},
    {"ticker": "1631.T", "label": "銀行 (1631)",           "short": "銀行", "group": "業種", "color": "#f43f5e", "has_5m": False},
    {"ticker": "1632.T", "label": "金融(除く銀行) (1632)", "short": "金融(除く銀行)", "group": "業種", "color": "#a855f7", "has_5m": False},
    {"ticker": "1633.T", "label": "不動産 (1633)",         "short": "不動産", "group": "業種", "color": "#eab308", "has_5m": False},
]

HOURLY_SLOTS = [
    {"key": "overnight", "hm": None,    "label": "夜間ギャップ",       "short": "夜間",   "detail": "前日終値→当日9:00始値"},
    {"key": "09:00",     "hm": "09:00", "label": "9時台 (9:00〜10:00)", "short": "9時台",  "detail": "寄り付き〜10:00"},
    {"key": "10:00",     "hm": "10:00", "label": "10時台 (10:00〜11:00)","short": "10時台", "detail": "前場中盤"},
    {"key": "11:00",     "hm": "11:00", "label": "11時台 (11:00〜11:30)","short": "11時台", "detail": "前場引けまで30分"},
    {"key": "12:00",     "hm": "12:00", "label": "12時台 (12:30〜13:00)","short": "12時台", "detail": "後場寄り30分"},
    {"key": "13:00",     "hm": "13:00", "label": "13時台 (13:00〜14:00)","short": "13時台", "detail": "後場中盤"},
    {"key": "14:00",     "hm": "14:00", "label": "14時台 (14:00〜15:00)","short": "14時台", "detail": "旧大引け帯 / 延長前は終盤"},
    {"key": "15:00",     "hm": "15:00", "label": "15時台 (15:00〜15:30)","short": "15時台", "detail": "延長30分枠 (2024/11/5〜新設)"},
]


def _fetch_merge_intraday(ticker: str, interval: str, period: str, tag: str) -> pd.DataFrame:
    """Yahoo Financeから時間足/分足を取得し、既存CSVがあれば結合して長期蓄積する"""
    safe_sym = ticker.replace(".T", "").replace("^", "IDX_")
    csv_path = RAW_DIR / f"RAW_INTRADAY_{tag}_{safe_sym}.csv"
    fresh = yf.Ticker(ticker).history(period=period, interval=interval)
    if not fresh.empty:
        if fresh.index.tz is not None:
            fresh.index = fresh.index.tz_convert("Asia/Tokyo").tz_localize(None)
        fresh = fresh[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "Close"])
        fresh.index.name = "datetime"
    frames = []
    if csv_path.exists():
        try:
            old = pd.read_csv(csv_path, parse_dates=["datetime"]).set_index("datetime")
            frames.append(old[["Open", "High", "Low", "Close", "Volume"]])
        except Exception:
            pass
    if not fresh.empty:
        frames.append(fresh)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    merged.reset_index().to_csv(csv_path, index=False)
    return merged


def analyze_intraday_patterns(ohlcv_daily: dict):
    """1日の時間帯別アナリシス：
    1) 60分足（取得上限730営業日）：15:00終了時代 vs 15:30終了時代の時間帯別比較
    2) 5分足（取得上限60営業日）：寄り付き〜延長30分(15:00-15:30)の5分刻み精密推移
    3) 日足5年比較：15:00時代 過去5年(2019/11〜2024/11) vs 15:30時代(2024/11〜現在)の夜間 vs 日中構造比較
    """
    print("Step 6.9: Fetching & analyzing intraday hourly (730d max), 5-min (60d max) & 5Y daily regime comparison...")
    cutoff = pd.Timestamp("2024-11-05")
    pre_5y_start = pd.Timestamp("2019-11-05")

    hourly_by_ticker = {}
    fivemin_by_ticker = {}
    daily_5y_compare = []
    flat_hourly_rows = []

    def calc_slot_stats(rets: pd.Series, ranges: pd.Series | None = None):
        r = rets.dropna()
        r = r[(r > -15.0) & (r < 15.0)]
        if len(r) < 5:
            return None
        t_stat, p_val = stats.ttest_1samp(r, 0.0)
        p_clean = round(float(p_val), 4) if not math.isnan(p_val) else 1.0
        mean_r = float(r.mean())
        ann_approx = ((1.0 + mean_r / 100.0) ** 245 - 1.0) * 100.0
        rng_val = round(float(ranges.dropna().mean()), 3) if (ranges is not None and len(ranges.dropna()) >= 5) else None
        return {
            "n": int(len(r)),
            "mean_pct": round(mean_r, 4),
            "median_pct": round(float(r.median()), 4),
            "win_rate_pct": round(float((r > 0).mean() * 100.0), 1),
            "std_pct": round(float(r.std()), 3),
            "range_pct": rng_val,
            "ann_approx_pct": round(float(ann_approx), 1),
            "p_val": p_clean,
        }

    for meta in INTRADAY_TARGETS:
        t = meta["ticker"]
        # --- 1) 60m analysis (max 730 trading days) ---
        df60 = _fetch_merge_intraday(t, "60m", "730d", "60M")
        if df60.empty:
            continue
        df60 = df60.copy()
        df60["hm"] = df60.index.strftime("%H:%M")
        df60["d"] = df60.index.normalize()
        df60["ret_oc"] = (df60["Close"] / df60["Open"] - 1.0) * 100.0
        df60["range_pct"] = (df60["High"] - df60["Low"]) / df60["Open"] * 100.0

        # Build overnight gap per trading day: prev trading day's valid closing bar -> today 09:00 Open
        day_open9 = df60[df60["hm"] == "09:00"].groupby("d")["Open"].first()
        # For PRE (<2024-11-05), valid close bar is 14:00 (since 15:00 bar is 95% zero-volume dummy); for POST, 15:00 or last bar
        pre_close_bars = df60[(df60["d"] < cutoff) & (df60["hm"] == "14:00")].groupby("d")["Close"].last()
        post_close_bars = df60[df60["d"] >= cutoff].groupby("d")["Close"].last()
        day_close = pd.concat([pre_close_bars, post_close_bars]).sort_index()
        day_close = day_close[~day_close.index.duplicated(keep="last")]
        day_frame = pd.DataFrame({"open9": day_open9, "close_eod": day_close}).dropna()
        day_frame["overnight_pct"] = (day_frame["open9"] / day_frame["close_eod"].shift(1) - 1.0) * 100.0

        pre_df = df60[df60["d"] < cutoff]
        post_df = df60[df60["d"] >= cutoff]
        pre_on = day_frame.loc[day_frame.index < cutoff, "overnight_pct"]
        post_on = day_frame.loc[day_frame.index >= cutoff, "overnight_pct"]

        pre_slots = {}
        post_slots = {}
        for sl in HOURLY_SLOTS:
            k = sl["key"]
            if k == "overnight":
                pre_slots[k] = calc_slot_stats(pre_on, None)
                post_slots[k] = calc_slot_stats(post_on, None)
            elif k == "15:00":
                # 15:00-15:30 did not exist before 2024-11-05
                pre_slots[k] = None
                sub_post = post_df[post_df["hm"] == "15:00"]
                post_slots[k] = calc_slot_stats(sub_post["ret_oc"], sub_post["range_pct"])
            else:
                sub_pre = pre_df[pre_df["hm"] == k]
                sub_post = post_df[post_df["hm"] == k]
                pre_slots[k] = calc_slot_stats(sub_pre["ret_oc"], sub_pre["range_pct"])
                post_slots[k] = calc_slot_stats(sub_post["ret_oc"], sub_post["range_pct"])

            flat_hourly_rows.append({
                "ticker": t,
                "label": meta["short"],
                "group": meta.get("group", "業種"),
                "slot": sl["label"],
                "pre_mean_pct": pre_slots[k]["mean_pct"] if pre_slots[k] else None,
                "pre_win_pct": pre_slots[k]["win_rate_pct"] if pre_slots[k] else None,
                "pre_range_pct": pre_slots[k]["range_pct"] if pre_slots[k] else None,
                "post_mean_pct": post_slots[k]["mean_pct"] if post_slots[k] else None,
                "post_win_pct": post_slots[k]["win_rate_pct"] if post_slots[k] else None,
                "post_range_pct": post_slots[k]["range_pct"] if post_slots[k] else None,
            })

        # Build average cumulative 1-day intraday curve (prev close = 100.000)
        def build_day_curve(slot_dict: dict, include_15: bool):
            val = 100.0
            pts = [100.0]
            for sl in HOURLY_SLOTS:
                k = sl["key"]
                if k == "15:00" and not include_15:
                    pts.append(None)
                    continue
                st = slot_dict.get(k)
                if st:
                    val = val * (1.0 + st["mean_pct"] / 100.0)
                    pts.append(round(val, 4))
                else:
                    pts.append(round(val, 4))
            return pts

        hourly_by_ticker[t] = {
            **meta,
            "pre_start": str(pre_df["d"].min().date()) if not pre_df.empty else None,
            "pre_end": str(pre_df["d"].max().date()) if not pre_df.empty else None,
            "pre_days": int(pre_df["d"].nunique()),
            "post_start": str(post_df["d"].min().date()) if not post_df.empty else None,
            "post_end": str(post_df["d"].max().date()) if not post_df.empty else None,
            "post_days": int(post_df["d"].nunique()),
            "pre": pre_slots,
            "post": post_slots,
            "curve_pre": build_day_curve(pre_slots, include_15=False),
            "curve_post": build_day_curve(post_slots, include_15=True),
        }

        # --- 2) 5m analysis (max 60 trading days, key indices) ---
        if meta["has_5m"]:
            df5 = _fetch_merge_intraday(t, "5m", "60d", "5M")
            if not df5.empty:
                df5 = df5.copy()
                df5["hm"] = df5.index.strftime("%H:%M")
                df5["d"] = df5.index.normalize()
                df5["ret_oc"] = (df5["Close"] / df5["Open"] - 1.0) * 100.0
                df5["range_pct"] = (df5["High"] - df5["Low"]) / df5["Open"] * 100.0

                # Normalize each day relative to 09:00 Open = 100.0
                d_open = df5[df5["hm"] == "09:00"].groupby("d")["Open"].first()
                df5["day_open"] = df5["d"].map(d_open)
                df5["rel_idx"] = (df5["Close"] / df5["day_open"]) * 100.0

                # Valid TSE trading times only (09:00..11:25, 12:30..15:25)
                valid_hms = sorted([
                    hm for hm in df5["hm"].unique()
                    if ("09:00" <= hm <= "11:25") or ("12:30" <= hm <= "15:25")
                ])
                slots_5m = []
                for hm in valid_hms:
                    sub = df5[df5["hm"] == hm]
                    if len(sub) < 10:
                        continue
                    slots_5m.append({
                        "hm": hm,
                        "n": int(len(sub)),
                        "mean_ret_pct": round(float(sub["ret_oc"].mean()), 4),
                        "rel_idx_mean": round(float(sub["rel_idx"].dropna().mean()), 4),
                        "range_pct": round(float(sub["range_pct"].mean()), 4),
                        "win_rate_pct": round(float((sub["ret_oc"] > 0).mean() * 100.0), 1),
                    })
                ext_5m = [x for x in slots_5m if x["hm"] >= "14:45"]
                open_5m = [x for x in slots_5m if x["hm"] <= "09:30"]
                fivemin_by_ticker[t] = {
                    **meta,
                    "start": str(df5["d"].min().date()),
                    "end": str(df5["d"].max().date()),
                    "n_days": int(df5["d"].nunique()),
                    "slots": slots_5m,
                    "extension_slots": ext_5m,
                    "opening_slots": open_5m,
                }

        # --- 3) 5-year daily comparison: 15:00 era (2019/11/05..2024/11/01) vs 15:30 era (2024/11/05..now) ---
        if t in ohlcv_daily:
            ddf = ohlcv_daily[t][["open", "high", "low", "close"]].copy()
        elif t == "^N225":
            raw_n = pd.read_csv(RAW_DIR / "RAW_N225_LONG.csv", parse_dates=["date"]).set_index("date")
            ddf = raw_n[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
        else:
            ddf = pd.DataFrame()

        if not ddf.empty:
            ddf = ddf.sort_index()
            ddf["overnight"] = (ddf["open"] / ddf["close"].shift(1) - 1.0) * 100.0
            ddf["intraday"] = (ddf["close"] / ddf["open"] - 1.0) * 100.0
            ddf["day_range"] = (ddf["high"] - ddf["low"]) / ddf["open"] * 100.0
            ddf["total_day"] = ddf["close"].pct_change() * 100.0

            d_pre5 = ddf[(ddf.index >= pre_5y_start) & (ddf.index < cutoff)].dropna()
            d_post = ddf[ddf.index >= cutoff].dropna()
            if len(d_pre5) >= 100 and len(d_post) >= 50:
                daily_5y_compare.append({
                    "ticker": t,
                    "label": meta["label"],
                    "short": meta["short"],
                    "pre5_days": int(len(d_pre5)),
                    "pre5_overnight_pct": round(float(d_pre5["overnight"].mean()), 4),
                    "pre5_intraday_pct": round(float(d_pre5["intraday"].mean()), 4),
                    "pre5_intraday_win": round(float((d_pre5["intraday"] > 0).mean() * 100.0), 1),
                    "pre5_range_pct": round(float(d_pre5["day_range"].mean()), 3),
                    "pre5_vol_ann": round(float(d_pre5["total_day"].std() * np.sqrt(245)), 1),
                    "post_days": int(len(d_post)),
                    "post_overnight_pct": round(float(d_post["overnight"].mean()), 4),
                    "post_intraday_pct": round(float(d_post["intraday"].mean()), 4),
                    "post_intraday_win": round(float((d_post["intraday"] > 0).mean() * 100.0), 1),
                    "post_range_pct": round(float(d_post["day_range"].mean()), 3),
                    "post_vol_ann": round(float(d_post["total_day"].std() * np.sqrt(245)), 1),
                })

    pd.DataFrame(flat_hourly_rows).to_csv(PROC_DIR / "intraday_hourly.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily_5y_compare).to_csv(PROC_DIR / "intraday_daily_5y_compare.csv", index=False, encoding="utf-8-sig")

    topix_h = hourly_by_ticker.get("1306.T", {})
    topix_5m = fivemin_by_ticker.get("1306.T", {})
    return {
        "cutoff_date": "2024-11-05",
        "data_limits_note": (
            "Qlibの標準公式データには日本株の過去分足/時間足は含まれず、無料API（Yahoo Finance）の上限は"
            "60分足＝最大730営業日（2023/12〜現在）、5分足＝最大60営業日です。"
            "そのため『15:00終了時代の過去5年分(2019/11〜2024/11)』は日足ベースの夜間vs日中構造で完全比較し、"
            "1時間刻みの時間帯別分析は取得上限の730営業日（15:00時代 約10.5ヶ月 vs 15:30時代 全期間約2年超）で直接比較しています。"
            "さらに本ツールは毎月の自動更新時に過去の時間足・5分足CSVへ自動追記蓄積します。"
        ),
        "hourly_slots": HOURLY_SLOTS,
        "curve_labels": ["前日終値", "9:00始値(夜間)", "10:00", "11:00", "11:30(前引)", "13:00", "14:00", "15:00", "15:30(大引)"],
        "pre_hourly_span": f"{topix_h.get('pre_start')} 〜 {topix_h.get('pre_end')} ({topix_h.get('pre_days')}営業日)",
        "post_hourly_span": f"{topix_h.get('post_start')} 〜 {topix_h.get('post_end')} ({topix_h.get('post_days')}営業日)",
        "fivemin_span": f"{topix_5m.get('start')} 〜 {topix_5m.get('end')} ({topix_5m.get('n_days')}営業日)",
        "daily_5y_pre_span": "2019-11-05 〜 2024-11-01 (過去5年)",
        "daily_5y_post_span": f"2024-11-05 〜 {topix_h.get('post_end')}",
        "default_ticker": "1306.T",
        "targets": [
            {"ticker": m["ticker"], "label": m["label"], "short": m["short"], "group": m.get("group", "業種"), "color": m["color"], "has_5m": m["has_5m"]}
            for m in INTRADAY_TARGETS if m["ticker"] in hourly_by_ticker
        ],
        "hourly": hourly_by_ticker,
        "fivemin": fivemin_by_ticker,
        "daily_5y_compare": daily_5y_compare,
    }


def generate_charts(overview_df, pivot_ret, topix_monthly, sim_df, eq_df, oos_eq, imp_mean, windows_map, nisa_bundle, forecast_bundle, zodiac_bundle, intraday_bundle):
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

    # Chart 8: 4-Window Sector CAGR Comparison (All vs 5y vs 3y vs 1y)
    ov_all = pd.DataFrame(windows_map["all"]["overview"]).set_index("name")
    ov_5y = pd.DataFrame(windows_map["5y"]["overview"]).set_index("name")
    ov_3y = pd.DataFrame(windows_map["3y"]["overview"]).set_index("name")
    ov_1y = pd.DataFrame(windows_map["1y"]["overview"]).set_index("name")
    sec_names = [n for n in SECTORS.values() if n in ov_1y.index and n in ov_3y.index and n in ov_5y.index and n in ov_all.index]
    comp = pd.DataFrame({
        "全期間": ov_all.loc[sec_names, "CAGR(%)"],
        "直近5年": ov_5y.loc[sec_names, "CAGR(%)"],
        "直近3年": ov_3y.loc[sec_names, "CAGR(%)"],
        "直近1年": ov_1y.loc[sec_names, "CAGR(%)"],
    }).sort_values("直近1年", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 9), dpi=180)
    y = np.arange(len(comp))
    h = 0.20
    ax.barh(y + 1.5 * h, comp["直近1年"], height=h, label="直近1年 リターン (%)", color="#f59e0b")
    ax.barh(y + 0.5 * h, comp["直近3年"], height=h, label="直近3年 年率 (%)", color="#10b981")
    ax.barh(y - 0.5 * h, comp["直近5年"], height=h, label="直近5年 年率 (%)", color="#3b82f6")
    ax.barh(y - 1.5 * h, comp["全期間"], height=h, label="全期間 年率 (%)", color="#64748b")
    ax.set_yticks(y)
    ax.set_yticklabels(comp.index, fontsize=9.5)
    ax.set_xlabel("年率リターン (%)")
    ax.set_title("業種別 期間シフト比較（全期間 vs 直近5年 vs 直近3年 vs 直近1年）", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "08_period_comparison_3y_5y.png")
    plt.close()

    # Chart 9: 6M / 12M Future Forecast Fan Chart (TOPIX & Nikkei High Dividend 50)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)
    for ax, fkey in zip(axes, ["1306.T", "1489.T"]):
        fs = forecast_bundle["series"].get(fkey)
        if not fs:
            continue
        all_labels = fs["hist_dates"] + fs["future_dates"]
        nh = len(fs["hist_dates"])
        x_hist = np.arange(nh)
        x_fut = np.arange(nh - 1, nh + len(fs["future_dates"]))
        ax.plot(x_hist, fs["hist_vals"], color="#111827", linewidth=2.2, label="直近1年の実績")
        ax.fill_between(x_fut, [100.0] + fs["p10"], [100.0] + fs["p90"], color="#3b82f6", alpha=0.14, label="90%予想レンジ (10〜90%)")
        ax.fill_between(x_fut, [100.0] + fs["p25"], [100.0] + fs["p75"], color="#10b981", alpha=0.28, label="標準レンジ (25〜75%)")
        ax.plot(x_fut, [100.0] + fs["p50"], color="#059669", linewidth=2.4, linestyle="--", label="中央値予想 (標準)")
        ax.axvline(nh - 1, color="#64748b", linestyle=":", linewidth=1.2)
        ax.axvline(nh - 1 + 6, color="#f59e0b", linestyle=":", linewidth=1.1, alpha=0.8)
        step = max(1, len(all_labels) // 8)
        ax.set_xticks(np.arange(len(all_labels))[::step])
        ax.set_xticklabels(all_labels[::step], rotation=30, fontsize=8)
        ax.set_ylabel("現在=100万円とした推移イメージ")
        ax.set_title(
            f"{fs['label']}\n半年後予想: {fs['summary_6m']['med_ret_pct']:+.1f}% (上昇確率{fs['summary_6m']['prob_up_pct']}%) / "
            f"1年後: {fs['summary_12m']['med_ret_pct']:+.1f}% (確率{fs['summary_12m']['prob_up_pct']}%)",
            fontsize=10.5, fontweight="bold"
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "09_future_forecast.png")
    plt.close()

    # Chart 10: 12-Year Zodiac Cycle Analysis (62 years Nikkei 225) & Simulation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.15, 1]})
    zs = zodiac_bundle["zodiac_stats"]
    z_labels = [f"{z['kanji']}\n({z['yomi']})" for z in zs]
    z_vals = [z["mean_ret_pct"] for z in zs]
    z_colors = [
        "#f59e0b" if z["is_current"] else ("#ec4899" if z["is_next"] else ("#10b981" if z["mean_ret_pct"] >= 0 else "#ef4444"))
        for z in zs
    ]
    bars = ax1.bar(np.arange(12), z_vals, color=z_colors, alpha=0.88)
    ax1.axhline(0, color="#111827", linewidth=0.9)
    for b, z in zip(bars, zs):
        h_val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h_val + (0.7 if h_val >= 0 else -1.8), f"{h_val:+.1f}%\n({z['win_rate_pct']:.0f}%)", ha="center", va="bottom" if h_val >= 0 else "top", fontsize=7.5)
    ax1.set_xticks(np.arange(12))
    ax1.set_xticklabels(z_labels, fontsize=9)
    ax1.set_ylabel("年平均リターン (%) / 括弧内は勝率")
    ax1.set_title(
        f"干支（十二支）別 日経平均の年平均リターン ({zodiac_bundle['n_years_total']}年間・5周超)\n"
        f"橙={zodiac_bundle['current_year']}年({zodiac_bundle['current_zodiac']['kanji']}) / 桃={zodiac_bundle['next_year']}年({zodiac_bundle['next_zodiac']['kanji']})",
        fontsize=10.5, fontweight="bold"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    sim_yrs = zodiac_bundle["simulation"]["years"]
    sim_c = zodiac_bundle["simulation"]["curves"]
    ax2.plot(sim_yrs, sim_c["buy_hold"], label="日経平均ずっと保有", color="#111827", linewidth=2.2)
    ax2.plot(sim_yrs, sim_c["avoid_weak3"], label="弱気3干支(丑午未)退避", color="#10b981", linewidth=2.2)
    ax2.plot(sim_yrs, sim_c["half_uma_hitsuji"], label="午・未年だけ半分縮小", color="#3b82f6", linewidth=2.0)
    ax2.plot(sim_yrs, sim_c["strong6_only"], label="強気6干支だけ投資", color="#f59e0b", linewidth=1.8, linestyle="--")
    ax2.set_yscale("log")
    ax2.set_ylabel("資産推移 (1964年末=100万円・対数)")
    ax2.set_title("干支12年サイクル連動シミュレーション (1965〜2026年)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "10_zodiac_12y_cycle.png")
    plt.close()

    # Chart 11: Intraday Hourly & 5-Min Analysis (15:00 close era vs 15:30 close era)
    h1306 = intraday_bundle["hourly"].get("1306.T")
    fm1306 = intraday_bundle["fivemin"].get("1306.T")
    if h1306 and fm1306:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.15, 1]})
        slots = intraday_bundle["hourly_slots"]
        x = np.arange(len(slots))
        w = 0.36
        pre_vals = [h1306["pre"][s["key"]]["mean_pct"] if h1306["pre"].get(s["key"]) else 0.0 for s in slots]
        post_vals = [h1306["post"][s["key"]]["mean_pct"] if h1306["post"].get(s["key"]) else 0.0 for s in slots]
        ax1.bar(x - w / 2, pre_vals, width=w, label=f"15:00終了時代 ({h1306['pre_days']}日)", color="#64748b", alpha=0.88)
        ax1.bar(x + w / 2, post_vals, width=w, label=f"15:30終了時代 ({h1306['post_days']}日)", color="#10b981", alpha=0.90)
        ax1.axhline(0, color="#111827", linewidth=0.9)
        ax1.set_xticks(x)
        ax1.set_xticklabels([s["short"] for s in slots], fontsize=9)
        ax1.set_ylabel("1時間帯あたり平均リターン (%)")
        ax1.set_title("TOPIX (1306) 時間帯別リターン比較：15:00時代 vs 15:30時代", fontsize=11, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8.5)

        s5 = fm1306["slots"]
        x5 = np.arange(len(s5))
        y5 = [p["rel_idx_mean"] for p in s5]
        ax2.plot(x5, y5, color="#2563eb", linewidth=2.2, label="TOPIX (1306) 5分足平均推移")
        fm1489 = intraday_bundle["fivemin"].get("1489.T")
        if fm1489 and len(fm1489["slots"]) == len(s5):
            ax2.plot(x5, [p["rel_idx_mean"] for p in fm1489["slots"]], color="#10b981", linewidth=2.0, label="日経高配当50 (1489)")
        ax2.axhline(100.0, color="#94a3b8", linestyle="--", linewidth=1)
        ext_idx = next((i for i, p in enumerate(s5) if p["hm"] == "15:00"), None)
        if ext_idx is not None:
            ax2.axvspan(ext_idx, len(s5) - 1, color="#f59e0b", alpha=0.18, label="延長30分枠 (15:00〜15:30)")
        tick_pos = [i for i, p in enumerate(s5) if p["hm"] in ("09:00", "09:30", "10:00", "10:30", "11:00", "12:30", "13:00", "14:00", "15:00", "15:25")]
        ax2.set_xticks(tick_pos)
        ax2.set_xticklabels([s5[i]["hm"] for i in tick_pos], rotation=30, fontsize=8.5)
        ax2.set_ylabel("9:00始値 = 100 とした平均推移")
        ax2.set_title(f"5分足でみる1日の値動き推移 (直近{fm1306['n_days']}営業日)", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="best", fontsize=8)
        plt.tight_layout()
        plt.savefig(CHART_DIR / "11_intraday_analysis.png")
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
        (9, "09_future_forecast.png"),
        (10, "10_zodiac_12y_cycle.png"),
        (11, "11_intraday_analysis.png"),
    ]}

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>日本株セクター・未来予測・干支12年・時間帯別・NISA高配当 静的レポート</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 antialiased">
  <div class="max-w-6xl mx-auto px-4 py-8 space-y-8">
    <header class="border-b border-slate-800 pb-4 flex flex-wrap justify-between items-center gap-4">
      <div>
        <h1 class="text-2xl font-bold text-white">日本株セクター・未来予測・干支12年・時間帯別・NISA高配当 静的レポート</h1>
        <p class="text-sm text-slate-400">データ期間: {data['meta']['start']} 〜 {data['meta']['end']} | 最終更新: {data['meta']['updated_at']}</p>
      </div>
      <a href="../index.html" class="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white">インタラクティブサイトへ戻る</a>
    </header>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図1. 1日の時間帯別アナリシス（15:00終了時代 vs 15:30終了時代 &amp; 5分足推移）</h2><img src="data:image/png;base64,{imgs[11]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図2. 半年後・1年後の未来シミュレーション（確率バンド付き予測）</h2><img src="data:image/png;base64,{imgs[9]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図3. 干支（十二支）12年サイクル分析＆62年シミュレーション</h2><img src="data:image/png;base64,{imgs[10]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図4. NISA高配当ウォッチ（直近5年 円建て推移 &amp; 利回り×成長力）</h2><img src="data:image/png;base64,{imgs[7]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図5. 業種別 期間シフト比較（全期間 vs 直近5年 vs 直近3年 vs 直近1年）</h2><img src="data:image/png;base64,{imgs[8]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図6. 月ごとの業種別パフォーマンス折れ線</h2><img src="data:image/png;base64,{imgs[6]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図7. 業種 × 月別リターン早見表（ヒートマップ）</h2><img src="data:image/png;base64,{imgs[1]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図8. 冬相場(11-4月) vs 夏相場(5-10月) 比較</h2><img src="data:image/png;base64,{imgs[2]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図9. 増えやすさ × 値動きの荒さ分布</h2><img src="data:image/png;base64,{imgs[3]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図10. 自動売買ルール 資産推移シミュレーション</h2><img src="data:image/png;base64,{imgs[4]}" class="w-full rounded-lg"/></div>
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5"><h2 class="font-bold mb-3">図11. AI翌月予測テスト &amp; 判断材料ランキング</h2><img src="data:image/png;base64,{imgs[5]}" class="w-full rounded-lg"/></div>
  </div>
</body>
</html>"""
    (REPORT_DIR / "jp_sector_qlib_report.html").write_text(html, encoding="utf-8")


def main():
    updated_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M JST")
    print(f"=== JP Stock Sector, Forecast, Zodiac & NISA Lab ({updated_at}) ===")

    print("Step 1: Fetching raw Yahoo Finance data & cleansing (Total Return)...")
    ohlcv, close_df, vol_df = fetch_and_clean_all()

    print("Step 2-4: Building multi-window analysis (All / 5Y / 3Y / 1Y)...")
    win_all, overview_df, anom_df, pivot_ret, pivot_ex, topix_monthly, sim_df, tom_df, dow_df, mar_sep_df = build_window_bundle(close_df, "all", "全期間 (2008〜)", None)
    win_5y, ov_5y_df, _, _, _, _, _, _, _, _ = build_window_bundle(close_df, "5y", "直近5年", 5)
    win_3y, ov_3y_df, _, _, _, _, _, _, _, _ = build_window_bundle(close_df, "3y", "直近3年", 3)
    win_1y, ov_1y_df, _, _, _, _, _, _, _, _ = build_window_bundle(close_df, "1y", "直近1年", 1)

    windows_map = {"all": win_all, "5y": win_5y, "3y": win_3y, "1y": win_1y}

    overview_df.to_csv(PROC_DIR / "sector_overview.csv", index=False, encoding="utf-8-sig")
    ov_5y_df.to_csv(PROC_DIR / "sector_overview_5y.csv", index=False, encoding="utf-8-sig")
    ov_3y_df.to_csv(PROC_DIR / "sector_overview_3y.csv", index=False, encoding="utf-8-sig")
    ov_1y_df.to_csv(PROC_DIR / "sector_overview_1y.csv", index=False, encoding="utf-8-sig")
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

    nisa_bundle, nisa_df, nisa_tr_jpy = analyze_nisa_watchlist(ohlcv, close_df)
    forecast_bundle, forecast_df = run_future_forecast(close_df, nisa_tr_jpy, n_sims=5000)
    zodiac_bundle, zodiac_df = analyze_zodiac_cycle(close_df)
    intraday_bundle = analyze_intraday_patterns(ohlcv)

    print("Step 7: Generating 11 high-DPI charts...")
    generate_charts(overview_df, pivot_ret, topix_monthly, sim_df, eq_df, oos_eq, imp_mean, windows_map, nisa_bundle, forecast_bundle, zodiac_bundle, intraday_bundle)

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
        "windows": windows_map,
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
        "nisa_watch": nisa_bundle,
        "forecast": forecast_bundle,
        "zodiac": zodiac_bundle,
        "intraday": intraday_bundle,
    }

    web_payload_clean = sanitize_json(web_payload)
    payload_str = json.dumps(web_payload_clean, ensure_ascii=False, indent=2, allow_nan=False)
    (PROC_DIR / "web_payload.json").write_text(payload_str, encoding="utf-8")
    (PROC_DIR / "web_payload.js").write_text(f"window.__QUANT_DATA__ = {payload_str};\n", encoding="utf-8")
    (PROC_DIR / "nisa_watch.json").write_text(json.dumps(sanitize_json(nisa_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (PROC_DIR / "forecast.json").write_text(json.dumps(sanitize_json(forecast_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (PROC_DIR / "zodiac.json").write_text(json.dumps(sanitize_json(zodiac_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (PROC_DIR / "intraday.json").write_text(json.dumps(sanitize_json(intraday_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (PROC_DIR / "lgbm_summary.json").write_text(json.dumps(sanitize_json(lgbm_summary), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    dashboard_data = sanitize_json({
        **web_payload_clean,
        "monthly_anomalies": anom_df.to_dict(orient="records"),
    })
    (PROC_DIR / "dashboard_data.json").write_text(json.dumps(dashboard_data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    build_static_html_report(web_payload_clean)

    report_lines = [
        "# 日本株セクター・未来予測・干支12年・NISA高配当 確定レポート",
        f"- データ期間: {close_df.index.min().date()} 〜 {close_df.index.max().date()}",
        f"- 最終更新: {updated_at}",
        "",
        "## 1. 半年後・1年後の未来シミュレーション予想ランキング（5,000回モンテカルロ）",
        forecast_df[["label", "m6_med_pct", "m6_prob_up", "m12_med_pct", "m12_p25_pct", "m12_p75_pct", "m12_prob_up"]].to_markdown(index=False),
        "",
        f"## 2. 干支（十二支）12年サイクル分析（日経平均 {zodiac_bundle['n225_start']} 〜 {zodiac_bundle['n225_end']}・{zodiac_bundle['n_years_total']}年間）",
        zodiac_df[["kanji", "yomi", "proverb", "n_years", "mean_ret_pct", "median_ret_pct", "win_rate_pct", "proverb_verdict"]].to_markdown(index=False),
        "",
        "## 3. NISA 高配当ウォッチ（円建て 1年/3年/5年・分配利回り）",
        nisa_df[["ticker", "short_name", "fee_fund", "ttm_yield_pct", "cagr_1y", "cagr_3y", "cagr_5y", "mdd_5y"]].to_markdown(index=False),
        "",
        "## 4. 期間別セクター概況：直近1年",
        ov_1y_df.sort_values("CAGR(%)", ascending=False).to_markdown(index=False),
        "",
        "## 5. 期間別セクター概況：直近3年",
        ov_3y_df.sort_values("Sharpe", ascending=False).to_markdown(index=False),
        "",
        "## 6. 全期間セクター別パフォーマンス概況",
        overview_df.sort_values("Sharpe", ascending=False).to_markdown(index=False),
    ]
    (REPORT_DIR / "report_clean.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("ALL DONE! 4-window (all/5y/3y/1y), 6M/12M forecast, 12Y zodiac cycle, NISA watch & 10 charts updated.")


if __name__ == "__main__":
    main()
