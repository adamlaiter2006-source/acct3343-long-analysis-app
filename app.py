"""
ACCT 3343 · Long Analysis App
Adam Laiter · Saint Mary's University · Fall 2026

SELL side  = earnings-quality and distress red flags (Ch. 3 STA, Ch. 3 SNOA, Ch. 4 Altman Z)
BUY side   = quality + value composite rank (Ch. 2 GPA and B/M), filtered for financial
             strength (Ch. 6 Piotroski F-score) and share actions (Ch. 8), with an optional
             Ch. 5 franchise (margin stability) rank.
Backtest   = the same rules applied each July 1 to statements that were at least six months old,
             with July-to-June returns (Ch. 10 timing).

The two sides use different analyses: no measure is used on one side and flipped on the other.
Missing values stay missing: nothing is filled with zero.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Clean Books, Fair Price · ACCT 3343", page_icon="📒", layout="wide")

# Companies used in my two 60-second pitches. The rules say they cannot be recommendations,
# so they are removed from the universe before anything is calculated.
PITCH_TICKERS = ["ADBE", "CTAS"]   # Adobe and Cintas (my 60-second pitches)

FORMATION_YEARS = [2023, 2024, 2025]
ALTMAN_ORIGINAL_CUTOFF = 2.675

INK = "#1f2a44"
SELL_RED = "#c0392b"
BUY_GREEN = "#1e8449"
NEUTRAL = "#b8c0cc"

METHOD = r"""
### Why these two analyses

**SELL = "the earnings are not real, or the firm may not survive."** Chapter 3 shows that manipulators and
future disappointments leave a trail in accruals: profits that are not matched by cash (STA) and operating assets
that pile up on the balance sheet (SNOA). Chapter 4 adds the Altman Z distress model so the screen also catches
firms that may not survive long enough for earnings quality to matter. A company is a SELL candidate only when
it carries several independent red flags.

**BUY = "a wonderful company at a fair price."** Chapter 2's quantitative-value version of the Magic Formula
ranks firms on quality (gross profitability, GPA) and price (book-to-market, B/M), adds the ranks and re-ranks.
Before ranking, two filters remove weak or diluting firms: Chapter 6's Piotroski F-score (financial strength) and
Chapter 8's share-action signal (a shrinking share count is consistent with buybacks). The optional Chapter 5 rank
adds gross-margin stability, the franchise test.

The two sides do **not** share a measure pointed in opposite directions: none of STA, SNOA or Altman Z is used
to pick BUYs, and none of GPA, B/M, F-score or share change is used to pick SELLs.

### Formulas (from the course notes and chapter notebooks)

| Measure | Formula | Chapter |
|---|---|---|
| GPA | (Revenue − COGS) ÷ Total assets | 2 |
| B/M | Stockholders' equity ÷ (Ordinary shares × fiscal-date close) | 2 |
| STA | (Net income − Operating cash flow) ÷ Total assets | 3 |
| SNOA | (Operating assets − Operating liabilities) ÷ Total assets, where Operating assets = Total assets − Cash and Operating liabilities = Total assets − ST debt & leases − LT debt & leases − Minority interest − Preferred stock − Common equity | 3 |
| Altman Z | 0.012·X1 + 0.014·X2 + 0.033·X3 + 0.006·X4 + 0.999·X5, with X1 = WC/TA, X2 = RE/TA, X3 = EBIT/TA, X4 = Market equity/Total liabilities (X1–X4 in percentage points), X5 = Sales/TA | 4 |
| Margin stability | Mean gross margin ÷ sample st. dev. of gross margin, latest 4 consecutive years | 5 |
| F-score | 9 binary signals: ROA > 0, CFO > 0, ΔROA > 0, CFO > ROA (assets at start of year), ΔLeverage < 0, ΔLiquidity > 0, no net equity issuance, ΔGross margin > 0, ΔAsset turnover > 0 | 6 |
| Δ shares | Ordinary shares this year ÷ last year − 1 | 8 |
| Backtest | Statement must be ≥ 6 months old on July 1; hold July → June; equal weights; adjusted closes | 10 |

### Data treatment
* **Universe:** the ~1,000 largest US-listed companies on NYSE and Nasdaq (market cap ≥ $300M) from Yahoo Finance's
  screener, pulled with `yfinance` in Colab. **Financial Services is removed** because accrual and Altman models do
  not fit bank balance sheets. Non-USD reporters are removed so ratios are not mixed across currencies. My two
  60-second-pitch companies are removed in both the notebook and this app.
* **Latest statement:** each company enters once, on its most recent annual statement. A firm is never moved to an
  older year to get a score.
* **Missing data stays missing.** A ratio needs positive, non-missing denominators. Course fallbacks only:
  working capital = CA − CL if not reported; total liabilities net of minority interest if total liabilities is
  missing; SNOA current debt = total debt − LT debt & leases; preferred stock = 0 only when the equity lines show it
  is structurally absent. F-scores count only when all 9 signals exist.
* **Percentiles are relative to the filtered universe**, so changing sectors or size changes who is flagged.
* **Limits:** Yahoo data can include restatements; market equity uses statement share counts at the fiscal-date
  price; sector labels are current, not historical.
"""

CONCLUSIONS = r"""
_Conclusions are written after the final data pull._
"""

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1350px;}
      h1, h2, h3 {letter-spacing: -0.01em;}
      .kicker {font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase; color: #6b7280; margin-bottom: 0.2rem;}
      .lede {font-size: 1.08rem; color: #374151; max-width: 900px;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:600;}
      .pill-sell {background:#fdecea; color:#c0392b;}
      .pill-buy {background:#e8f6ee; color:#1e8449;}
      div[data-testid="stMetricValue"] {font-size: 1.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# 1. Load data
# --------------------------------------------------------------------------------------
NUMERIC = [
    "fiscal_year", "total_revenue", "cost_of_revenue", "gross_profit", "ebit", "operating_income",
    "net_income", "total_assets", "current_assets", "cash_and_cash_equivalents",
    "current_liabilities", "current_debt_and_capital_lease_obligation",
    "long_term_debt_and_capital_lease_obligation", "long_term_debt", "total_debt",
    "total_liabilities", "total_liabilities_net_minority_interest", "minority_interest",
    "preferred_stock", "stockholders_equity", "common_stock_equity", "retained_earnings",
    "working_capital", "ordinary_shares_number", "operating_cash_flow", "free_cash_flow",
    "net_common_stock_issuance", "issuance_of_capital_stock", "repurchase_of_capital_stock",
    "fiscal_period_end_close", "current_market_cap",
]


@st.cache_data(show_spinner="Loading the company universe…")
def load_data(path="universe.csv"):
    raw = pd.read_csv(path)
    raw = raw[~raw["ticker"].isin(PITCH_TICKERS)].copy()
    raw["fiscal_period_end"] = pd.to_datetime(raw["fiscal_period_end"], errors="coerce")
    for col in NUMERIC:
        if col in raw:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            raw[col] = np.nan
    raw = raw.dropna(subset=["fiscal_period_end"])
    raw = raw.drop_duplicates(["ticker", "fiscal_period_end"], keep="first")
    return raw.sort_values(["ticker", "fiscal_period_end"]).reset_index(drop=True)


def pos(s):
    """Denominators must be positive and finite, otherwise the ratio stays missing."""
    return s.where(np.isfinite(s) & s.gt(0))


# --------------------------------------------------------------------------------------
# 2. Course measures, calculated for every firm-year (formulas from the chapter notebooks)
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Calculating course measures…")
def add_measures(raw):
    d = raw.copy()
    g = d.groupby("ticker", sort=False)

    # A prior year only counts if it is the consecutive annual statement (Ch. 6 rule)
    prev_date = g["fiscal_period_end"].shift()
    gap = (d["fiscal_period_end"] - prev_date).dt.days
    d["pair_ok"] = gap.between(350, 380) & g["fiscal_year"].diff().eq(1)

    def prev(col):
        return g[col].shift().where(d["pair_ok"])

    ta = pos(d["total_assets"])

    # --- Ch. 2 Quantitative value: GPA and book-to-market -------------------------------
    gp = d["gross_profit"].where(d["gross_profit"].notna(), d["total_revenue"] - d["cost_of_revenue"])
    d["GPA"] = gp / ta                                                  # (Revenue - COGS) / Total assets
    d["Market_Equity"] = d["ordinary_shares_number"] * d["fiscal_period_end_close"]
    d["BM"] = d["stockholders_equity"] / pos(d["Market_Equity"])        # Book value / Market cap

    # --- Ch. 3 Scaled total accruals ----------------------------------------------------
    d["STA"] = (d["net_income"] - d["operating_cash_flow"]) / ta         # (NI - CFO) / Total assets

    # --- Ch. 3 Scaled net operating assets (instructor's fallbacks) --------------------
    cur_debt = d["current_debt_and_capital_lease_obligation"]
    resid = d["total_debt"] - d["long_term_debt_and_capital_lease_obligation"]
    cur_debt = cur_debt.where(cur_debt.notna(), resid.where(resid.ge(-d["total_assets"].abs() * 1e-9)).clip(lower=0))
    mi = d["minority_interest"]
    mi_resid = d["total_assets"] - d["total_liabilities_net_minority_interest"] - d["stockholders_equity"]
    tol = d["total_assets"].abs() * 1e-4
    mi_recon = mi_resid.where(mi_resid.abs().gt(tol), 0.0).where(mi_resid.ge(-tol))
    mi = mi.where(mi.notna(), mi_recon)
    pref = d["preferred_stock"]
    pref = pref.where(pref.notna(), pd.Series(0.0, index=d.index).where(
        d[["total_assets", "common_stock_equity", "stockholders_equity"]].notna().all(axis=1)))
    op_assets = d["total_assets"] - d["cash_and_cash_equivalents"]
    op_liabs = (d["total_assets"] - cur_debt - d["long_term_debt_and_capital_lease_obligation"]
                - mi - pref - d["common_stock_equity"])
    d["SNOA"] = (op_assets - op_liabs) / ta

    # --- Ch. 4 Altman Z (course coefficients; X1-X4 in percentage points) --------------
    wc = d["working_capital"].where(d["working_capital"].notna(), d["current_assets"] - d["current_liabilities"])
    tl = d["total_liabilities"].where(d["total_liabilities"].notna(), d["total_liabilities_net_minority_interest"])
    x1 = wc / ta * 100
    x2 = d["retained_earnings"] / ta * 100
    x3 = d["ebit"] / ta * 100
    x4 = d["Market_Equity"] / pos(tl) * 100
    x5 = d["total_revenue"] / ta
    d["Altman_Z"] = 0.012 * x1 + 0.014 * x2 + 0.033 * x3 + 0.006 * x4 + 0.999 * x5

    # --- Ch. 6 Piotroski F-score (instructor's canonical version) ------------------------
    beg_assets = pos(prev("total_assets"))
    d["ROA"] = d["net_income"] / beg_assets
    d["CFO_A"] = d["operating_cash_flow"] / beg_assets
    lev = d["long_term_debt"].where(d["long_term_debt"].ge(0)) / ta
    liq = d["current_assets"].where(d["current_assets"].ge(0)) / pos(d["current_liabilities"])
    gm = (d["total_revenue"] - d["cost_of_revenue"]) / pos(d["total_revenue"])
    turn = d["total_revenue"].where(d["total_revenue"].ge(0)) / beg_assets
    d["Gross_Margin"] = gm
    tmp = pd.DataFrame({"ticker": d["ticker"], "ROA": d["ROA"], "lev": lev, "liq": liq, "gm": gm, "turn": turn})
    tg = tmp.groupby("ticker", sort=False)
    ch = {k: tmp[k] - tg[k].shift().where(d["pair_ok"]) for k in ["ROA", "lev", "liq", "gm", "turn"]}

    def ind(cond, valid):
        return cond.where(valid).astype("float")

    net_eq = d["net_common_stock_issuance"]
    fb = net_eq.isna() & d["issuance_of_capital_stock"].ge(0) & d["repurchase_of_capital_stock"].le(0)
    net_eq = net_eq.where(~fb, d["issuance_of_capital_stock"] + d["repurchase_of_capital_stock"])
    signals = pd.DataFrame({
        "F_ROA": ind(d["ROA"].gt(0), d["ROA"].notna()),
        "F_CFO": ind(d["CFO_A"].gt(0), d["CFO_A"].notna()),
        "F_DROA": ind(ch["ROA"].gt(0), ch["ROA"].notna()),
        "F_ACCRUAL": ind(d["CFO_A"].gt(d["ROA"]), d["CFO_A"].notna() & d["ROA"].notna()),
        "F_DLEV": ind(ch["lev"].lt(0), ch["lev"].notna()),
        "F_DLIQ": ind(ch["liq"].gt(0), ch["liq"].notna()),
        "F_EQ": ind(net_eq.le(0), net_eq.notna()),
        "F_DGM": ind(ch["gm"].gt(0), ch["gm"].notna()),
        "F_DAT": ind(ch["turn"].gt(0), ch["turn"].notna()),
    })
    d = pd.concat([d, signals], axis=1)
    d["F_Score"] = signals.sum(axis=1, min_count=9)          # complete scores only
    d["F_Signals_Available"] = signals.count(axis=1)

    # --- Ch. 8 Share actions: change in shares outstanding -----------------------------
    d["Share_Change"] = d["ordinary_shares_number"] / pos(prev("ordinary_shares_number")) - 1

    # --- Ch. 5 Franchise: gross-margin stability over the latest 4 consecutive years ----
    gm_ok = gm.where(np.isfinite(gm))
    roll = pd.DataFrame({"ticker": d["ticker"], "gm": gm_ok, "pair": d["pair_ok"].astype(float)})
    rg = roll.groupby("ticker", sort=False)
    consecutive = rg["pair"].transform(lambda s: s.rolling(3, min_periods=3).sum()).eq(3)
    mean4 = rg["gm"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    sd4 = rg["gm"].transform(lambda s: s.rolling(4, min_periods=4).std(ddof=1))
    d["Margin_Stability"] = (mean4 / sd4.where(sd4.gt(0))).where(consecutive)

    return d.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------------------
# 3. Screening rules (shared by the live screen and the backtest)
# --------------------------------------------------------------------------------------
def pct_rank(s):
    return s.rank(pct=True, method="average")


def run_screen(snap, p):
    """snap: one row per company. p: dict of filter settings. Returns snapshot with flags."""
    s = snap.copy()

    # SELL side — red flags, percentiles measured inside the filtered universe
    s["STA_pct"] = pct_rank(s["STA"])
    s["SNOA_pct"] = pct_rank(s["SNOA"])
    s["Flag_STA"] = s["STA_pct"].ge(p["sta_pct"] / 100) & s["STA"].notna()
    s["Flag_SNOA"] = s["SNOA_pct"].ge(p["snoa_pct"] / 100) & s["SNOA"].notna()
    s["Flag_Altman"] = s["Altman_Z"].lt(p["z_cut"]) & s["Altman_Z"].notna()
    use = [f for f, on in [("Flag_STA", p["use_sta"]), ("Flag_SNOA", p["use_snoa"]), ("Flag_Altman", p["use_z"])] if on]
    s["Red_Flags"] = s[use].sum(axis=1) if use else 0
    s["SELL"] = s["Red_Flags"].ge(p["min_flags"]) if use else False
    s["SELL_Score"] = s["Red_Flags"] + s[["STA_pct", "SNOA_pct"]].mean(axis=1).fillna(0) / 10  # sort key only

    # BUY side — quality + value composite (rank, sum ranks, re-rank; lowest is best)
    elig = s["GPA"].notna() & s["BM"].gt(0)
    if p["fmin"] > 0:
        elig &= s["F_Score"].ge(p["fmin"])
    if p["buyback"]:
        elig &= s["Share_Change"].le(0)
    if p["method"] == "stability":
        elig &= s["Margin_Stability"].notna()
    s["BUY_Eligible"] = elig
    e = s[elig]
    ranks = [e["GPA"].rank(ascending=False, method="min"), e["BM"].rank(ascending=False, method="min")]
    if p["method"] == "stability":
        ranks.append(e["Margin_Stability"].rank(ascending=False, method="min"))
    s["Composite"] = np.nan
    if len(e):
        total = sum(ranks)
        s.loc[e.index, "Composite"] = total.rank(method="min")
    n_buy = int(p["n_buy"])
    s["BUY"] = s["Composite"].le(n_buy) & s["Composite"].notna()
    return s


def apply_universe_filters(snap, p, cap_col):
    s = snap[snap["sector"].isin(p["sectors"])]
    s = s[s[cap_col].ge(p["min_cap"] * 1e9)]
    return s


@st.cache_data(show_spinner=False)
def latest_snapshot(d):
    return d.sort_values("fiscal_period_end").groupby("ticker").tail(1).set_index("ticker", drop=False).rename_axis(None)


@st.cache_data(show_spinner=False)
def formation_snapshot(d, year):
    """Latest statement whose fiscal end + 6 months is strictly before July 1 (Ch. 10 rule)."""
    cutoff = pd.Timestamp(year, 7, 1)
    ok = (d["fiscal_period_end"] + pd.DateOffset(months=6)) < cutoff
    snap = d[ok].sort_values("fiscal_period_end").groupby("ticker").tail(1).set_index("ticker", drop=False).rename_axis(None).rename_axis(None)
    snap = snap[(cutoff - snap["fiscal_period_end"]).dt.days.le(548)]  # drop stale statements
    return snap


# --------------------------------------------------------------------------------------
# 4. Sidebar — every control feeds the screen
# --------------------------------------------------------------------------------------
raw = load_data()
data = add_measures(raw)
latest = latest_snapshot(data)

st.sidebar.markdown("### 📒 Screen settings")
all_sectors = sorted(latest["sector"].dropna().unique())
default_sectors = [x for x in all_sectors if x not in ("Real Estate",)]
sectors = st.sidebar.multiselect("Sectors to include", all_sectors, default=default_sectors,
                                 help="Financial Services is excluded from the data: accrual and Altman measures do not fit banks. "
                                      "Real Estate is off by default because REIT balance sheets distort SNOA and Altman Z.")
min_cap = st.sidebar.slider("Minimum market cap ($B)", 0.0, 20.0, 0.5, 0.5)

st.sidebar.markdown("#### 🔻 SELL: earnings-quality & distress flags")
use_sta = st.sidebar.checkbox("Accruals (STA, Ch. 3)", True)
sta_pct = st.sidebar.slider("Flag STA at or above percentile", 50, 99, 85, disabled=not use_sta)
use_snoa = st.sidebar.checkbox("Bloated balance sheet (SNOA, Ch. 3)", True)
snoa_pct = st.sidebar.slider("Flag SNOA at or above percentile", 50, 99, 85, disabled=not use_snoa)
use_z = st.sidebar.checkbox("Distress (Altman Z, Ch. 4)", True)
z_cut = st.sidebar.slider("Flag Altman Z below", 0.5, 3.0, 1.81, 0.01, disabled=not use_z)
n_active = int(use_sta) + int(use_snoa) + int(use_z)
if n_active >= 2:
    min_flags = st.sidebar.slider("Red flags required to SELL", 1, n_active, min(2, n_active))
else:
    min_flags = 1
    st.sidebar.caption("One active flag: any company carrying it is a SELL candidate." if n_active else "Turn on at least one red flag.")

st.sidebar.markdown("#### 🔺 BUY: quality + value composite")
method_label = st.sidebar.radio("Ranking methodology", ["GPA + B/M (Ch. 2 Quantitative Value)",
                                                        "GPA + B/M + Margin stability (Ch. 5 Franchise)"])
method = "stability" if "stability" in method_label else "qv"
fmin = st.sidebar.slider("Minimum Piotroski F-score (Ch. 6)", 0, 9, 6,
                         help="0 turns the filter off. Only complete 9-signal scores pass when the filter is on.")
buyback = st.sidebar.checkbox("Require flat or shrinking share count (Ch. 8)", True)
n_buy = st.sidebar.slider("Number of BUY candidates", 5, 50, 20)

P = dict(sectors=sectors, min_cap=min_cap, use_sta=use_sta, sta_pct=sta_pct, use_snoa=use_snoa,
         snoa_pct=snoa_pct, use_z=use_z, z_cut=z_cut, min_flags=min_flags, method=method,
         fmin=fmin, buyback=buyback, n_buy=n_buy)

# Live screen on the latest statements (current market cap for the size filter)
universe = apply_universe_filters(latest, P, "current_market_cap")
res = run_screen(universe, P)
sell = res[res["SELL"]].sort_values(["SELL_Score", "ticker"], ascending=[False, True])
buy = res[res["BUY"]].sort_values(["Composite", "ticker"])

# --------------------------------------------------------------------------------------
# 5. Page
# --------------------------------------------------------------------------------------
st.markdown('<div class="kicker">ACCT 3343 · Long Analysis App · Adam Laiter</div>', unsafe_allow_html=True)
st.title("Clean books, fair price")
st.markdown(
    f'<p class="lede">A screen of <b>{latest["ticker"].nunique():,}</b> US-listed companies. '
    "The <b>SELL</b> side looks for earnings that are not backed by cash, balance sheets that have bloated "
    "with accruals, and distress. The <b>BUY</b> side ranks profitable, cheap companies that pass a financial-strength "
    "check and are not diluting shareholders. Move any filter on the left and every table, chart and the backtest update.</p>",
    unsafe_allow_html=True,
)
if not sectors:
    st.warning("Select at least one sector in the sidebar.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies screened", f"{len(res):,}")
c2.metric("SELL candidates", f"{len(sell):,}")
c3.metric("BUY-eligible after filters", f"{int(res['BUY_Eligible'].sum()):,}")
c4.metric("BUY candidates", f"{len(buy):,}")

tab_screen, tab_chart, tab_test, tab_drill, tab_case, tab_method = st.tabs(
    ["Screen results", "Map of the universe", "Backtest", "Company drill-down", "Investment conclusions", "Methodology & data"])

fmt = {"GPA": "{:.1%}", "BM": "{:.2f}", "STA": "{:.1%}", "SNOA": "{:.1%}", "Altman_Z": "{:.2f}",
       "F_Score": "{:.0f}", "Share_Change": "{:+.1%}", "Margin_Stability": "{:.1f}", "Composite": "{:.0f}",
       "Red_Flags": "{:.0f}", "STA_pct": "{:.0%}", "SNOA_pct": "{:.0%}", "Cap_B": "${:,.1f}B"}


def show_table(df, cols, names):
    out = df[cols].copy()
    if "current_market_cap" in cols:
        out["current_market_cap"] = out["current_market_cap"] / 1e9
    out = out.rename(columns={"current_market_cap": "Cap_B"})
    cols2 = ["Cap_B" if c == "current_market_cap" else c for c in cols]
    styled = out[cols2].style.format({k: v for k, v in fmt.items() if k in cols2}, na_rep="n/a")
    st.dataframe(styled, hide_index=True, width="stretch",
                 column_config={c: st.column_config.Column(names.get(c, c)) for c in cols2})


NAMES = {"ticker": "Ticker", "company_name": "Company", "sector": "Sector", "Cap_B": "Mkt cap",
         "STA": "STA", "STA_pct": "STA pctile", "SNOA": "SNOA", "SNOA_pct": "SNOA pctile",
         "Altman_Z": "Altman Z", "Red_Flags": "Red flags", "GPA": "GPA", "BM": "B/M",
         "F_Score": "F-score", "Share_Change": "Δ shares", "Margin_Stability": "Margin stability",
         "Composite": "Composite rank", "fiscal_period_end": "Statement"}

with tab_screen:
    left = st.container()
    right = st.container()
    with left:
        st.markdown('<span class="pill pill-sell">SELL</span> &nbsp;**Earnings quality & distress**', unsafe_allow_html=True)
        st.caption(f"Flagged when a company carries at least {min_flags} of the active red flags. Sorted by flags, then by how extreme its accruals are.")
        show_table(sell, ["ticker", "company_name", "sector", "Red_Flags", "STA", "STA_pct", "SNOA", "SNOA_pct", "Altman_Z", "current_market_cap"], NAMES)
    with right:
        st.markdown('<span class="pill pill-buy">BUY</span> &nbsp;**Quality + value composite**', unsafe_allow_html=True)
        st.caption("Rank GPA (high = better) and B/M (high = cheaper), add the ranks, re-rank: lowest is best. "
                   "Only firms that pass the F-score and share-count filters are ranked.")
        cols = ["ticker", "company_name", "sector", "Composite", "GPA", "BM", "F_Score", "Share_Change"]
        if method == "stability":
            cols.insert(6, "Margin_Stability")
        show_table(buy, cols + ["current_market_cap"], NAMES)
    both = set(sell.index) & set(buy.index)
    if both:
        st.info(f"Conflict check: {', '.join(sorted(both))} appear on both lists. Treat them as unresolved rather than as a BUY.")

    st.markdown("##### Which red flags are doing the work?")
    flag_counts = pd.DataFrame({
        "Red flag": ["High accruals (STA)", "Bloated balance sheet (SNOA)", "Distress (Altman Z)"],
        "Companies flagged": [int(res["Flag_STA"].sum()) if use_sta else 0,
                              int(res["Flag_SNOA"].sum()) if use_snoa else 0,
                              int(res["Flag_Altman"].sum()) if use_z else 0],
        "Of these, SELL": [int((res["Flag_STA"] & res["SELL"]).sum()) if use_sta else 0,
                           int((res["Flag_SNOA"] & res["SELL"]).sum()) if use_snoa else 0,
                           int((res["Flag_Altman"] & res["SELL"]).sum()) if use_z else 0],
    })
    st.dataframe(flag_counts, hide_index=True, width="stretch")

with tab_chart:
    plot = res.copy()
    plot["Signal"] = np.where(plot["BUY"], "BUY", np.where(plot["SELL"], "SELL", "Neither"))
    plot = plot.dropna(subset=["GPA", "STA"])
    plot["GPA_c"] = plot["GPA"].clip(-0.2, 1.5)
    plot["STA_c"] = plot["STA"].clip(-0.3, 0.3)
    st.markdown("**Profitability against accruals.** BUY names should sit high on GPA; SELL names cluster on the right, where earnings run ahead of cash. Axes are clipped at extremes for readability.")
    fig = px.scatter(
        plot.sort_values("Signal", key=lambda s: s.map({"Neither": 0, "SELL": 1, "BUY": 2})),
        x="STA_c", y="GPA_c", color="Signal", hover_name="ticker",
        hover_data={"company_name": True, "sector": True, "GPA": ":.1%", "STA": ":.1%", "Altman_Z": ":.2f",
                    "BM": ":.2f", "F_Score": True, "GPA_c": False, "STA_c": False},
        color_discrete_map={"BUY": BUY_GREEN, "SELL": SELL_RED, "Neither": NEUTRAL},
        labels={"STA_c": "Scaled total accruals (STA)", "GPA_c": "Gross profitability (GPA)"}, height=520)
    fig.update_traces(marker=dict(size=8, opacity=0.8, line=dict(width=0)))
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend_title_text="", plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(gridcolor="#eef0f3", zeroline=True, zerolinecolor="#9aa3af")
    fig.update_yaxes(gridcolor="#eef0f3")
    st.plotly_chart(fig, width="stretch")

    sec = res.groupby("sector").agg(Screened=("ticker", "count"), SELL=("SELL", "sum"), BUY=("BUY", "sum")).reset_index()
    sec["SELL rate"] = sec["SELL"] / sec["Screened"]
    sec_long = sec.melt(id_vars="sector", value_vars=["SELL", "BUY"], var_name="Signal", value_name="Companies")
    fig2 = px.bar(sec_long, x="Companies", y="sector", color="Signal", orientation="h", barmode="group",
                  color_discrete_map={"BUY": BUY_GREEN, "SELL": SELL_RED}, height=420,
                  labels={"sector": ""})
    fig2.update_layout(plot_bgcolor="white", legend_title_text="", margin=dict(l=10, r=10, t=30, b=10),
                       title=dict(text="Where the candidates come from", font=dict(size=15)))
    st.plotly_chart(fig2, width="stretch")

with tab_test:
    st.markdown(
        "**Would these exact settings have worked?** Each July 1, the screen is rebuilt using only statements whose fiscal year "
        "ended at least six months earlier, then each list is held equal-weighted until June 30 (Chapter 10 timing). "
        "The size filter uses market cap at the fiscal date. Returns include dividends.")
    rows, holdings = [], {}
    for y in FORMATION_YEARS:
        rc = f"ret_{y}"
        if rc not in data.columns:
            continue
        snap = formation_snapshot(data, y)
        snap = snap[snap["sector"].isin(sectors) & snap["Market_Equity"].ge(min_cap * 1e9)]
        if snap.empty:
            continue
        # Some rules need several years of history (F-score: 3 years, share change: 2, margin stability: 4).
        # Yahoo only supplies about four annual statements, so in early formation years a rule may be
        # impossible to calculate for most firms. Rather than silently emptying the BUY list, the rule is
        # dropped for that year and the table says so.
        Py, notes = dict(P), []
        if Py["fmin"] > 0 and snap["F_Score"].notna().mean() < 0.5:
            Py["fmin"] = 0; notes.append("F-score n/a")
        if Py["buyback"] and snap["Share_Change"].notna().mean() < 0.5:
            Py["buyback"] = False; notes.append("share change n/a")
        if Py["method"] == "stability" and snap["Margin_Stability"].notna().mean() < 0.5:
            Py["method"] = "qv"; notes.append("stability n/a")
        r = run_screen(snap, Py)
        b, s_ = r[r["BUY"]], r[r["SELL"]]
        holdings[y] = (b, s_)
        rows.append({
            "Holding period": f"Jul {y} – Jun {y + 1}",
            "Rules dropped (too little history)": ", ".join(notes) or "none",
            "year": y,
            "BUY list": b[rc].mean(),
            "SELL list": s_[rc].mean(),
            "Equal-weight universe": r[rc].mean(),
            "S&P 500 (SPY)": data[f"spy_{rc}"].dropna().iloc[0] if f"spy_{rc}" in data and data[f"spy_{rc}"].notna().any() else np.nan,
            "BUY n": len(b), "SELL n": len(s_),
            "Missing returns": int(b[rc].isna().sum() + s_[rc].isna().sum()),
        })
    if not rows:
        st.warning("No completed holding periods in the data file.")
    else:
        bt = pd.DataFrame(rows)
        series = ["BUY list", "SELL list", "Equal-weight universe", "S&P 500 (SPY)"]
        bt[series] = bt[series].astype(float)
        bt["BUY − SELL spread"] = bt["BUY list"] - bt["SELL list"]
        long_bt = bt.melt(id_vars="Holding period", value_vars=series, var_name="Portfolio", value_name="Return")
        fig3 = px.bar(long_bt, x="Holding period", y="Return", color="Portfolio", barmode="group", height=420,
                      color_discrete_map={"BUY list": BUY_GREEN, "SELL list": SELL_RED,
                                          "Equal-weight universe": "#7f8c9d", "S&P 500 (SPY)": INK})
        fig3.update_layout(yaxis_tickformat=".0%", plot_bgcolor="white", legend_title_text="",
                           margin=dict(l=10, r=10, t=10, b=10))
        fig3.update_yaxes(gridcolor="#eef0f3", zerolinecolor="#9aa3af")
        a, b_ = st.columns([3, 2], gap="large")
        with a:
            st.plotly_chart(fig3, width="stretch")
        with b_:
            rets = bt.set_index("year")[series]
            wealth = (1 + rets).prod(skipna=False)   # a missing year makes the total missing, never skipped
            cagr = wealth ** (1 / len(rets)) - 1
            wealth = wealth.to_frame().T
            st.markdown("**$1 invested, compounded across all periods**")
            summary = pd.DataFrame({"Ending value": wealth.iloc[-1], "CAGR": cagr})
            st.dataframe(summary.style.format({"Ending value": "${:.2f}", "CAGR": "{:.1%}"}, na_rep="n/a"),
                         width="stretch")
            spread = bt["BUY − SELL spread"]
            st.metric("Average BUY − SELL spread per year", f"{spread.mean():+.1%}" if spread.notna().any() else "n/a",
                      help="Positive means the BUY list beat the SELL list: the two analyses separated winners from losers.")
        show = bt.drop(columns=["year"]).copy()
        st.dataframe(show.style.format({c: "{:+.1%}" for c in series + ["BUY − SELL spread"]}, na_rep="n/a"),
                     hide_index=True, width="stretch")
        pick = st.selectbox("See the holdings for", [r["Holding period"] for r in rows])
        y = int(pick.split()[1])
        b, s_ = holdings[y]
        h1, h2 = st.columns(2)
        with h1:
            st.markdown('<span class="pill pill-buy">BUY holdings</span>', unsafe_allow_html=True)
            st.dataframe(b[["ticker", "company_name", "GPA", "BM", "F_Score", f"ret_{y}"]].sort_values(f"ret_{y}", ascending=False)
                         .style.format({"GPA": "{:.1%}", "BM": "{:.2f}", "F_Score": "{:.0f}", f"ret_{y}": "{:+.1%}"}, na_rep="n/a"),
                         hide_index=True, width="stretch")
        with h2:
            st.markdown('<span class="pill pill-sell">SELL holdings</span>', unsafe_allow_html=True)
            st.dataframe(s_[["ticker", "company_name", "STA", "SNOA", "Altman_Z", f"ret_{y}"]].sort_values(f"ret_{y}")
                         .style.format({"STA": "{:.1%}", "SNOA": "{:.1%}", "Altman_Z": "{:.2f}", f"ret_{y}": "{:+.1%}"}, na_rep="n/a"),
                         hide_index=True, width="stretch")
        st.caption("Limits: only three holding periods; the universe is today's large companies, so firms that failed or shrank "
                   "since 2023 are missing (survivorship bias); Yahoo statements can include restatements; six months is an "
                   "assumed filing lag, not the actual filing date. A good backtest is evidence, not proof of skill (Ch. 10).")

with tab_drill:
    options = res.sort_values("ticker")
    default_t = buy.index[0] if len(buy) else options.index[0]
    labels = {t: f"{t} · {n}" for t, n in zip(options["ticker"], options["company_name"].fillna(""))}
    t = st.selectbox("Company", list(labels), index=list(labels).index(default_t), format_func=lambda x: labels[x])
    row = res.loc[t]
    status = "BUY" if row["BUY"] else ("SELL" if row["SELL"] else "Neither list")
    pill = "pill-buy" if status == "BUY" else ("pill-sell" if status == "SELL" else "")
    st.markdown(f"### {row['company_name']} ({t}) <span class='pill {pill}'>{status}</span>", unsafe_allow_html=True)
    st.caption(f"{row['sector']} · {row.get('industry', '')} · latest statement {row['fiscal_period_end'].date()}")
    m = st.columns(6)
    m[0].metric("GPA", f"{row['GPA']:.1%}" if pd.notna(row["GPA"]) else "n/a")
    m[1].metric("B/M", f"{row['BM']:.2f}" if pd.notna(row["BM"]) else "n/a")
    m[2].metric("F-score", f"{row['F_Score']:.0f}/9" if pd.notna(row["F_Score"]) else f"n/a ({int(row['F_Signals_Available'])}/9 signals)")
    m[3].metric("STA", f"{row['STA']:.1%}" if pd.notna(row["STA"]) else "n/a",
                f"{row['STA_pct']:.0%} pctile" if pd.notna(row["STA_pct"]) else None, delta_color="off")
    m[4].metric("SNOA", f"{row['SNOA']:.1%}" if pd.notna(row["SNOA"]) else "n/a",
                f"{row['SNOA_pct']:.0%} pctile" if pd.notna(row["SNOA_pct"]) else None, delta_color="off")
    m[5].metric("Altman Z", f"{row['Altman_Z']:.2f}" if pd.notna(row["Altman_Z"]) else "n/a")
    fs = ["F_ROA", "F_CFO", "F_DROA", "F_ACCRUAL", "F_DLEV", "F_DLIQ", "F_EQ", "F_DGM", "F_DAT"]
    fnames = ["ROA > 0", "CFO > 0", "ROA improved", "CFO > ROA", "Leverage fell", "Liquidity rose",
              "No equity issued", "Margin rose", "Turnover rose"]
    st.markdown("**F-score signals:** " + " · ".join(
        f"{'✅' if row[f] == 1 else ('❌' if row[f] == 0 else '➖')} {n}" for f, n in zip(fs, fnames)))
    hist = data[data["ticker"].eq(t)].sort_values("fiscal_period_end")
    hl = hist.melt(id_vars="fiscal_period_end", value_vars=["GPA", "STA", "SNOA", "Gross_Margin"], var_name="Measure", value_name="Value")
    fig4 = px.line(hl, x="fiscal_period_end", y="Value", color="Measure", markers=True, height=360,
                   labels={"fiscal_period_end": "Fiscal year end", "Value": ""})
    fig4.update_layout(yaxis_tickformat=".0%", plot_bgcolor="white", legend_title_text="", margin=dict(l=10, r=10, t=10, b=10))
    fig4.update_yaxes(gridcolor="#eef0f3")
    st.plotly_chart(fig4, width="stretch")
    st.dataframe(hist[["fiscal_period_end", "total_revenue", "gross_profit", "net_income", "operating_cash_flow",
                       "total_assets", "stockholders_equity", "Market_Equity", "Altman_Z", "Share_Change"]]
                 .assign(fiscal_period_end=lambda x: x["fiscal_period_end"].dt.date)
                 .style.format({c: "{:,.0f}" for c in ["total_revenue", "gross_profit", "net_income", "operating_cash_flow",
                                                       "total_assets", "stockholders_equity", "Market_Equity"]}
                               | {"Altman_Z": "{:.2f}", "Share_Change": "{:+.1%}"}, na_rep="n/a"),
                 hide_index=True, width="stretch")


def buy_case(r):
    parts = [f"GPA of {r['GPA']:.0%} puts it in the top {1 - pct_rank(res['GPA'])[r.name]:.0%} of screened firms for profitability"]
    parts.append(f"B/M of {r['BM']:.2f} ({'cheaper than' if r['BM'] > res['BM'].median() else 'close to'} the universe median of {res['BM'].median():.2f})")
    if pd.notna(r["F_Score"]):
        parts.append(f"an F-score of {r['F_Score']:.0f}/9")
    if pd.notna(r["Share_Change"]):
        parts.append(f"a share count that moved {r['Share_Change']:+.1%} last year")
    risk = []
    if pd.notna(r["STA_pct"]) and r["STA_pct"] > 0.7:
        risk.append(f"accruals are high (STA in the {r['STA_pct']:.0%} percentile), so check that earnings convert to cash")
    if pd.notna(r["Altman_Z"]) and r["Altman_Z"] < ALTMAN_ORIGINAL_CUTOFF:
        risk.append(f"Altman Z of {r['Altman_Z']:.2f} is below the original 2.675 cutoff")
    if not risk:
        risk.append("a high B/M can also mean the market expects falling profits; the screen cannot tell cheap from cheap-for-a-reason")
    return "; ".join(parts) + ". **Key risk:** " + "; ".join(risk) + "."


def sell_case(r):
    parts = []
    if r["Flag_STA"]:
        parts.append(f"net income exceeds operating cash flow by {r['STA']:.1%} of assets (STA, {r['STA_pct']:.0%} percentile)")
    if r["Flag_SNOA"]:
        parts.append(f"net operating assets equal {r['SNOA']:.0%} of total assets (SNOA, {r['SNOA_pct']:.0%} percentile)")
    if r["Flag_Altman"]:
        parts.append(f"Altman Z of {r['Altman_Z']:.2f} is below the {z_cut:.2f} distress cutoff")
    risk = "accrual flags can reflect legitimate growth in receivables or inventory, so the next step is the notes to the statements"
    return "; ".join(parts) + f". **What would change my mind:** {risk}."


with tab_case:
    st.markdown("### What the screen says right now")
    st.caption("These cases rebuild themselves from the current filter settings. My written conclusions follow below.")
    cb, cs = st.columns(2, gap="large")
    with cb:
        st.markdown('<span class="pill pill-buy">Top BUY names</span>', unsafe_allow_html=True)
        for _, r in buy.head(3).iterrows():
            st.markdown(f"**{r['company_name']} ({r['ticker']})** — {buy_case(r)}")
        if buy.empty:
            st.write("No company passes the current BUY filters. Loosen the F-score or share-count filter.")
    with cs:
        st.markdown('<span class="pill pill-sell">Top SELL names</span>', unsafe_allow_html=True)
        for _, r in sell.head(3).iterrows():
            st.markdown(f"**{r['company_name']} ({r['ticker']})** — {sell_case(r)}")
        if sell.empty:
            st.write("No company carries enough red flags. Lower the percentile cutoffs or the flags required.")
    st.divider()
    st.markdown("### My conclusions (default settings)")
    st.markdown(CONCLUSIONS)

with tab_method:
    st.markdown(METHOD)
    cov = res[["GPA", "BM", "STA", "SNOA", "Altman_Z", "F_Score", "Share_Change", "Margin_Stability"]].notna().mean()
    st.markdown("**Data coverage in the current screen** (share of companies with each measure; missing values are never set to zero)")
    st.dataframe(cov.rename("Coverage").to_frame().T.style.format("{:.0%}"), hide_index=True, width="stretch")
    st.download_button("Download the current screen (CSV)",
                       res.drop(columns=["pair_ok"], errors="ignore").to_csv(index=False).encode(),
                       "screen_results.csv", "text/csv")
