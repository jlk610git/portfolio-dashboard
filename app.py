import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone
import numpy as np
import requests

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="metric-container"] {
    background: #161b2e;
    border: 1px solid #2a3050;
    border-radius: 10px;
    padding: 16px 20px;
}
[data-testid="stMetricValue"] > div { font-size: 1.4rem; font-weight: 700; }
[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #8892b0; }
.news-item { padding: 6px 0; border-bottom: 1px solid #2a3050; }
.section-header { color: #00d4aa; font-size: 1rem; font-weight: 600; margin-bottom: 4px; }
.tweet-card {
    background: #161b2e;
    border: 1px solid #2a3050;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.tweet-meta { font-size: 0.75rem; color: #8892b0; margin-top: 6px; }
.badge-bull { background:#0d3d2e; color:#00d4aa; border-radius:4px; padding:2px 7px; font-size:0.7rem; font-weight:600; }
.badge-bear { background:#3d1a1a; color:#ff6b6b; border-radius:4px; padding:2px 7px; font-size:0.7rem; font-weight:600; }
.badge-neutral { background:#2a3050; color:#8892b0; border-radius:4px; padding:2px 7px; font-size:0.7rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def parse_typed_input(ticker_str: str, shares_str: str) -> pd.DataFrame:
    tickers = [t.strip().upper() for t in ticker_str.split(",") if t.strip()]
    if not tickers:
        return pd.DataFrame(columns=["ticker", "shares"])
    if shares_str.strip():
        try:
            shares = [float(s.strip()) for s in shares_str.split(",") if s.strip()]
            shares = (shares + [1.0] * len(tickers))[: len(tickers)]
        except ValueError:
            shares = [1.0] * len(tickers)
    else:
        shares = [1.0] * len(tickers)
    return pd.DataFrame({"ticker": tickers, "shares": shares})


def normalize_uploaded_df(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).lower().strip() for c in df.columns]
    rename = {}
    for col in df.columns:
        if col in ("ticker", "symbol", "stock", "tickers", "symbols"):
            rename[col] = "ticker"
            break
    for col in df.columns:
        if col in ("shares", "quantity", "qty", "amount", "units", "position"):
            rename[col] = "shares"
            break
    df = df.rename(columns=rename)
    if "ticker" not in df.columns:
        st.error("Could not find a ticker/symbol column. Make sure your file has a column named 'ticker' or 'symbol'.")
        return pd.DataFrame(columns=["ticker", "shares"])
    if "shares" not in df.columns:
        df["shares"] = 1.0
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(1.0)
    return df[["ticker", "shares"]].dropna(subset=["ticker"])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all(tickers: tuple) -> dict:
    results = {}
    for tk in tickers:
        info = {}
        hist = pd.DataFrame()
        cal = None
        news = []
        price = None

        try:
            t = yf.Ticker(tk)

            # fast_info is more reliable on cloud (avoids heavy scraping)
            try:
                fi = t.fast_info
                price = getattr(fi, "last_price", None) or getattr(fi, "previous_close", None)
            except Exception:
                fi = None

            # Full info — wrap separately so failure here doesn't kill everything
            try:
                info = t.info or {}
            except Exception:
                info = {}

            # Price fallback from info dict
            if not price:
                price = (
                    info.get("regularMarketPrice")
                    or info.get("currentPrice")
                    or info.get("previousClose")
                )

            # History — primary data source, most reliable
            try:
                hist = t.history(period="1y", timeout=15)
            except Exception:
                hist = pd.DataFrame()

            # Final price fallback from history
            if not price and not hist.empty:
                price = float(hist["Close"].iloc[-1])

            # Backfill sparse info fields from fast_info when possible
            if fi is not None and not info:
                try:
                    info = {
                        "regularMarketPrice": price,
                        "fiftyTwoWeekHigh": getattr(fi, "year_high", None),
                        "fiftyTwoWeekLow": getattr(fi, "year_low", None),
                        "marketCap": getattr(fi, "market_cap", None),
                    }
                except Exception:
                    pass

            try:
                cal = t.calendar
            except Exception:
                cal = None

            try:
                news = (t.news or [])[:8]
            except Exception:
                news = []

            valid = (price is not None) or not hist.empty

            results[tk] = {
                "info": info,
                "hist": hist,
                "calendar": cal,
                "news": news,
                "valid": valid,
                "price_override": price,  # carry resolved price forward
            }
        except Exception as e:
            results[tk] = {"valid": False, "error": str(e), "info": {}, "hist": pd.DataFrame(), "news": []}
    return results


def safe(info: dict, *keys, default=None):
    for k in keys:
        v = info.get(k)
        if v is not None and v not in ("N/A", "", "None"):
            try:
                if isinstance(v, float) and np.isnan(v):
                    continue
            except TypeError:
                pass
            return v
    return default


def weighted_avg(series: pd.Series, weights: pd.Series) -> float | None:
    mask = series.notna() & weights.notna()
    if mask.sum() == 0:
        return None
    return float(np.average(series[mask], weights=weights[mask]))


def fmt_price(v):
    if pd.isna(v):
        return "N/A"
    if v >= 1:
        return f"${v:,.2f}"
    return f"${v:.4f}"


def fmt_mcap(v):
    if pd.isna(v) or v == 0:
        return "—"
    if v >= 1e12:
        return f"${v/1e12:.2f}T"
    if v >= 1e9:
        return f"${v/1e9:.2f}B"
    if v >= 1e6:
        return f"${v/1e6:.2f}M"
    return f"${v:,.0f}"


def parse_earnings_date(cal):
    """Extract earnings date from yfinance calendar (handles dict or DataFrame)."""
    if cal is None:
        return None
    try:
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if ed:
                return str(ed[0] if isinstance(ed, list) else ed)[:10]
        elif isinstance(cal, pd.DataFrame):
            if "Earnings Date" in cal.index:
                val = cal.loc["Earnings Date"]
                return str(val.iloc[0] if hasattr(val, "iloc") else val)[:10]
            if "Earnings Date" in cal.columns:
                return str(cal["Earnings Date"].iloc[0])[:10]
    except Exception:
        pass
    return None


def unix_to_date(ts) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d")
    except Exception:
        return str(ts)[:10]


@st.cache_data(ttl=300, show_spinner=False)
def fetch_stocktwits(ticker: str, max_results: int = 20) -> list[dict]:
    url = f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return []
        data = r.json()
        messages = data.get("messages", [])
        today_utc = datetime.now(timezone.utc).date()
        results = []
        for m in messages:
            try:
                created = datetime.fromisoformat(m["created_at"].replace("Z", "+00:00"))
                if created.date() != today_utc:
                    continue
                sentiment_raw = (m.get("entities") or {}).get("sentiment") or {}
                sentiment = (sentiment_raw.get("basic") or "").capitalize() or "Neutral"
                results.append({
                    "username": m["user"]["username"],
                    "name": m["user"]["name"],
                    "body": m["body"],
                    "likes": (m.get("likes") or {}).get("total", 0),
                    "created_at": created,
                    "sentiment": sentiment,
                    "url": f"https://stocktwits.com/{m['user']['username']}/message/{m['id']}",
                })
            except Exception:
                continue
        results.sort(key=lambda x: x["likes"], reverse=True)
        return results[:max_results]
    except Exception:
        return []


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Portfolio Dashboard")
    st.divider()

    method = st.radio(
        "Input method",
        ["Type tickers", "Upload CSV", "Upload Excel"],
        label_visibility="collapsed",
    )

    portfolio_df: pd.DataFrame | None = None

    if method == "Type tickers":
        ticker_str = st.text_area(
            "Tickers (comma-separated)",
            placeholder="AAPL, MSFT, GOOGL, AMZN",
            height=80,
        )
        shares_str = st.text_area(
            "Shares per ticker — optional, same order",
            placeholder="100, 50, 25, 30",
            height=60,
        )
        if st.button("Load Portfolio", type="primary", use_container_width=True):
            if ticker_str.strip():
                portfolio_df = parse_typed_input(ticker_str, shares_str)
                st.session_state["portfolio_df"] = portfolio_df
            else:
                st.warning("Enter at least one ticker.")

    elif method == "Upload CSV":
        uploaded = st.file_uploader("Drop your CSV here", type=["csv"])
        if uploaded:
            try:
                df_raw = pd.read_csv(uploaded)
                portfolio_df = normalize_uploaded_df(df_raw)
                if not portfolio_df.empty:
                    st.session_state["portfolio_df"] = portfolio_df
                    st.success(f"Loaded {len(portfolio_df)} holdings")
            except Exception as e:
                st.error(f"Error: {e}")

    elif method == "Upload Excel":
        uploaded = st.file_uploader("Drop your Excel file here", type=["xlsx", "xls"])
        if uploaded:
            try:
                df_raw = pd.read_excel(uploaded)
                portfolio_df = normalize_uploaded_df(df_raw)
                if not portfolio_df.empty:
                    st.session_state["portfolio_df"] = portfolio_df
                    st.success(f"Loaded {len(portfolio_df)} holdings")
            except Exception as e:
                st.error(f"Error: {e}")

    # Persist across reruns
    if portfolio_df is None and "portfolio_df" in st.session_state:
        portfolio_df = st.session_state["portfolio_df"]

    if portfolio_df is not None and not portfolio_df.empty:
        st.divider()
        equal_wt = portfolio_df["shares"].nunique() == 1 and portfolio_df["shares"].iloc[0] == 1.0
        st.caption(f"{len(portfolio_df)} tickers loaded")
        if equal_wt:
            st.info("No share counts provided → equal weighting", icon="ℹ️")

        with st.expander("Edit holdings"):
            edited = st.data_editor(
                portfolio_df,
                column_config={
                    "ticker": st.column_config.TextColumn("Ticker"),
                    "shares": st.column_config.NumberColumn("Shares", min_value=0),
                },
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
            )
            if st.button("Apply edits", use_container_width=True):
                portfolio_df = edited.copy()
                st.session_state["portfolio_df"] = portfolio_df
                st.cache_data.clear()
                st.rerun()

    st.divider()
    st.caption("Data via Yahoo Finance · refreshes every 5 min")


# ─── Landing Screen ───────────────────────────────────────────────────────────
if portfolio_df is None or portfolio_df.empty:
    st.title("Portfolio Dashboard")
    st.markdown("""
Enter your holdings in the sidebar to get started.

**CSV / Excel format** (shares column optional):
```
ticker, shares
AAPL,   100
MSFT,   50
OTCM,   200
```
Omit shares for equal weighting.
""")
    st.stop()


# ─── Fetch Data ───────────────────────────────────────────────────────────────
tickers_tuple = tuple(portfolio_df["ticker"].str.upper().unique().tolist())

with st.spinner("Fetching market data..."):
    raw = fetch_all(tickers_tuple)


# ─── Build Enriched DataFrame ─────────────────────────────────────────────────
rows = []
for _, row in portfolio_df.iterrows():
    tk = row["ticker"]
    shares = float(row["shares"])
    d = raw.get(tk, {})

    if not d.get("valid"):
        rows.append({"ticker": tk, "name": tk, "shares": shares, "valid": False})
        continue

    info = d.get("info", {})
    hist = d.get("hist", pd.DataFrame())

    price = d.get("price_override") or safe(info, "regularMarketPrice", "currentPrice", "previousClose")
    if price is None and not hist.empty:
        price = float(hist["Close"].iloc[-1])

    prev_close = safe(info, "regularMarketPreviousClose", "previousClose")
    day_chg = ((price - prev_close) / prev_close * 100) if (price and prev_close) else np.nan

    w52_high = safe(info, "fiftyTwoWeekHigh")
    w52_low = safe(info, "fiftyTwoWeekLow")
    if not hist.empty:
        if w52_high is None:
            w52_high = float(hist["High"].max())
        if w52_low is None:
            w52_low = float(hist["Low"].min())

    market_value = price * shares if price is not None else np.nan

    ex_div_raw = safe(info, "exDividendDate")
    ex_div_str = unix_to_date(ex_div_raw) if ex_div_raw else "—"

    rows.append({
        "ticker": tk,
        "name": safe(info, "shortName", "longName", default=tk),
        "shares": shares,
        "price": float(price) if price else np.nan,
        "day_chg": day_chg,
        "market_value": market_value,
        "sector": safe(info, "sector", default="Unknown"),
        "industry": safe(info, "industry", default="Unknown"),
        "country": safe(info, "country", default="Unknown"),
        "market_cap": safe(info, "marketCap", default=np.nan),
        "pe": safe(info, "trailingPE", "forwardPE", default=np.nan),
        "pb": safe(info, "priceToBook", default=np.nan),
        "beta": safe(info, "beta", default=np.nan),
        "div_yield": float(safe(info, "dividendYield", default=0) or 0),
        "div_rate": float(safe(info, "dividendRate", default=0) or 0),
        "ex_div": ex_div_str,
        "w52_high": float(w52_high) if w52_high is not None else np.nan,
        "w52_low": float(w52_low) if w52_low is not None else np.nan,
        "analyst": safe(info, "recommendationKey", default="—"),
        "valid": True,
    })

df = pd.DataFrame(rows)
vdf = df[df["valid"] == True].copy()

if vdf.empty:
    st.error("Could not load data for any of the provided tickers.")
    st.stop()

# Compute weights
mv_sum = vdf["market_value"].sum()
if pd.isna(mv_sum) or mv_sum == 0:
    vdf["weight"] = 1.0 / len(vdf)
else:
    vdf["weight"] = vdf["market_value"].fillna(0) / mv_sum

invalid = df[df["valid"] == False]
if not invalid.empty:
    st.warning(f"No data found for: {', '.join(invalid['ticker'].tolist())} — skipped.")


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_portfolio, tab_tweets = st.tabs(["📈 Portfolio", "🐦 StockTwits Feed"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PORTFOLIO
# ══════════════════════════════════════════════════════════════════════════════
with tab_portfolio:
    st.title("Portfolio Dashboard")

    w_pe = weighted_avg(vdf["pe"], vdf["weight"])
    w_pb = weighted_avg(vdf["pb"], vdf["weight"])
    w_beta = weighted_avg(vdf["beta"], vdf["weight"])
    w_div = weighted_avg(vdf["div_yield"], vdf["weight"])
    total_val = vdf["market_value"].sum()
    n_sectors = vdf["sector"].nunique()

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    with c1:
        st.metric("Holdings", len(vdf))
    with c2:
        st.metric("Sectors", n_sectors)
    with c3:
        st.metric("Portfolio Value", f"${total_val:,.0f}" if not np.isnan(total_val) else "N/A")
    with c4:
        st.metric("Wtd. P/E", f"{w_pe:.1f}" if w_pe else "N/A")
    with c5:
        st.metric("Wtd. P/B", f"{w_pb:.2f}" if w_pb else "N/A")
    with c6:
        st.metric("Wtd. Beta", f"{w_beta:.2f}" if w_beta else "N/A")
    with c7:
        st.metric("Wtd. Div Yield", f"{w_div*100:.2f}%" if w_div else "N/A")

    st.divider()

    # ─── Allocation Charts ────────────────────────────────────────────────────
    col_l, col_m, col_r = st.columns([1, 1, 1.4])
    chart_bg = "rgba(0,0,0,0)"
    chart_layout = dict(paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, margin=dict(t=10, b=10, l=10, r=10), font=dict(color="#e8eaf0"))

    weight_col = "market_value" if not vdf["market_value"].isna().all() else "shares"

    with col_l:
        st.markdown('<p class="section-header">Holdings Allocation</p>', unsafe_allow_html=True)
        fig1 = px.pie(
            vdf.sort_values(weight_col, ascending=False),
            values=weight_col,
            names="ticker",
            hole=0.48,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig1.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        fig1.update_layout(**chart_layout, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with col_m:
        st.markdown('<p class="section-header">Sector Allocation</p>', unsafe_allow_html=True)
        sector_df = vdf.groupby("sector")["weight"].sum().reset_index()
        fig2 = px.pie(
            sector_df,
            values="weight",
            names="sector",
            hole=0.48,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig2.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        fig2.update_layout(**chart_layout, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    with col_r:
        st.markdown('<p class="section-header">Sector Treemap</p>', unsafe_allow_html=True)
        tree_df = vdf[["sector", "ticker", "weight", "name"]].copy()
        tree_df["pct"] = (tree_df["weight"] * 100).round(1)
        fig3 = px.treemap(
            tree_df,
            path=["sector", "ticker"],
            values="weight",
            color="pct",
            color_continuous_scale="teal",
            hover_data={"name": True, "pct": ":.1f"},
            color_continuous_midpoint=tree_df["pct"].mean(),
        )
        fig3.update_layout(**chart_layout, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ─── Holdings Table ───────────────────────────────────────────────────────
    st.markdown('<p class="section-header" style="font-size:1.1rem">Holdings</p>', unsafe_allow_html=True)

    table = vdf[[
        "ticker", "name", "price", "day_chg", "market_value",
        "sector", "market_cap", "pe", "pb", "beta", "div_yield", "analyst"
    ]].copy()

    table["div_yield"] = table["div_yield"] * 100
    table.columns = ["Ticker", "Name", "Price", "Day %", "Value ($)", "Sector", "Mkt Cap", "P/E", "P/B", "Beta", "Div %", "Analyst"]

    st.dataframe(
        table.style
            .format({
                "Price": lambda x: fmt_price(x),
                "Day %": lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A",
                "Value ($)": lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A",
                "Mkt Cap": lambda x: fmt_mcap(x),
                "P/E": lambda x: f"{x:.1f}" if pd.notna(x) else "—",
                "P/B": lambda x: f"{x:.2f}" if pd.notna(x) else "—",
                "Beta": lambda x: f"{x:.2f}" if pd.notna(x) else "—",
                "Div %": lambda x: f"{x:.2f}%" if x > 0 else "—",
                "Analyst": lambda x: str(x).upper() if x and x != "—" else "—",
            })
            .applymap(
                lambda x: "color: #00d4aa" if isinstance(x, str) and "+" in x else
                          ("color: #ff6b6b" if isinstance(x, str) and x.startswith("-") else ""),
                subset=["Day %"]
            ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # ─── 52-Week Range ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header" style="font-size:1.1rem">52-Week Price Range</p>', unsafe_allow_html=True)

    range_df = vdf[["ticker", "w52_low", "price", "w52_high"]].dropna().copy()
    range_df = range_df[(range_df["w52_high"] > range_df["w52_low"])]

    if not range_df.empty:
        fig_range = go.Figure()

        for _, r in range_df.sort_values("ticker").iterrows():
            rng = r["w52_high"] - r["w52_low"]
            pos_pct = ((r["price"] - r["w52_low"]) / rng * 100) if rng > 0 else 50

            fig_range.add_trace(go.Bar(
                x=[rng],
                base=[r["w52_low"]],
                y=[r["ticker"]],
                orientation="h",
                marker=dict(color="#2a3050", line=dict(width=0)),
                showlegend=False,
                hoverinfo="skip",
                width=0.4,
            ))

            fig_range.add_trace(go.Scatter(
                x=[r["price"]],
                y=[r["ticker"]],
                mode="markers",
                marker=dict(
                    size=12,
                    color="#00d4aa" if pos_pct >= 50 else "#ff9f43",
                    line=dict(width=2, color="#e8eaf0"),
                    symbol="circle",
                ),
                showlegend=False,
                hovertemplate=(
                    f"<b>{r['ticker']}</b><br>"
                    f"Price: {fmt_price(r['price'])}<br>"
                    f"52W Low: {fmt_price(r['w52_low'])}<br>"
                    f"52W High: {fmt_price(r['w52_high'])}<br>"
                    f"Position: {pos_pct:.0f}% of range"
                    "<extra></extra>"
                ),
            ))

        fig_range.update_layout(
            **chart_layout,
            height=max(200, len(range_df) * 44),
            barmode="overlay",
            xaxis=dict(title="Price ($)", gridcolor="#2a3050", zeroline=False),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", categoryorder="category ascending"),
        )
        st.plotly_chart(fig_range, use_container_width=True)

    st.divider()

    # ─── Correlation Heatmap ──────────────────────────────────────────────────
    st.markdown('<p class="section-header" style="font-size:1.1rem">Price Correlation (1 Year)</p>', unsafe_allow_html=True)

    price_series = {}
    for tk in vdf["ticker"].tolist():
        hist = raw.get(tk, {}).get("hist", pd.DataFrame())
        if not hist.empty and "Close" in hist.columns:
            price_series[tk] = hist["Close"]

    if len(price_series) >= 2:
        price_matrix = pd.DataFrame(price_series).dropna(how="all")
        corr = price_matrix.pct_change().corr()

        fig_corr = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
        fig_corr.update_layout(
            **chart_layout,
            height=max(300, len(corr) * 45),
            coloraxis_colorbar=dict(title="ρ", tickfont=dict(color="#e8eaf0")),
        )
        fig_corr.update_traces(textfont=dict(size=10))
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.caption("Need at least 2 holdings with price history for correlation.")

    st.divider()

    # ─── Earnings & Dividends ─────────────────────────────────────────────────
    col_earn, col_div = st.columns(2)

    with col_earn:
        st.markdown('<p class="section-header" style="font-size:1.1rem">Earnings Calendar</p>', unsafe_allow_html=True)
        earn_rows = []
        for tk in vdf["ticker"].tolist():
            ed = parse_earnings_date(raw.get(tk, {}).get("calendar"))
            if ed:
                earn_rows.append({"Ticker": tk, "Earnings Date": ed})
        if earn_rows:
            earn_df = pd.DataFrame(earn_rows).sort_values("Earnings Date")
            st.dataframe(earn_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No upcoming earnings data available for these tickers.")

    with col_div:
        st.markdown('<p class="section-header" style="font-size:1.1rem">Dividend Tracker</p>', unsafe_allow_html=True)
        div_rows = []
        for _, r in vdf.iterrows():
            if r["div_yield"] > 0:
                annual_income = r["div_rate"] * r["shares"] if r["div_rate"] > 0 else np.nan
                div_rows.append({
                    "Ticker": r["ticker"],
                    "Yield": f"{r['div_yield']*100:.2f}%",
                    "Annual Div/Share": f"${r['div_rate']:.2f}" if r["div_rate"] > 0 else "—",
                    "Annual Income": f"${annual_income:,.2f}" if not np.isnan(annual_income) else "—",
                    "Ex-Date": r["ex_div"],
                })
        if div_rows:
            div_display = pd.DataFrame(div_rows)
            st.dataframe(div_display, hide_index=True, use_container_width=True)

            total_div_income = sum(
                r["div_rate"] * r["shares"]
                for _, r in vdf.iterrows()
                if r["div_yield"] > 0 and r["div_rate"] > 0
            )
            if total_div_income > 0:
                st.metric("Est. Annual Dividend Income", f"${total_div_income:,.2f}")
        else:
            st.caption("No dividend-paying stocks in portfolio.")

    st.divider()

    # ─── News Feed ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header" style="font-size:1.1rem">Recent News</p>', unsafe_allow_html=True)

    news_items = []
    for tk in vdf["ticker"].tolist():
        for article in raw.get(tk, {}).get("news", []):
            try:
                ts = article.get("providerPublishTime", 0)
                pub_dt = datetime.fromtimestamp(int(ts)) if ts else None
                news_items.append({
                    "ticker": tk,
                    "title": article.get("title", ""),
                    "publisher": article.get("publisher", ""),
                    "link": article.get("link", "#"),
                    "dt": pub_dt,
                })
            except Exception:
                pass

    if news_items:
        news_df = (
            pd.DataFrame(news_items)
            .dropna(subset=["title"])
            .sort_values("dt", ascending=False)
            .drop_duplicates(subset=["title"])
            .head(25)
        )
        for _, item in news_df.iterrows():
            date_str = item["dt"].strftime("%b %d, %Y") if item["dt"] else ""
            st.markdown(
                f'<div class="news-item">'
                f'<span style="color:#00d4aa;font-weight:600;font-size:0.8rem">[{item["ticker"]}]</span> '
                f'<a href="{item["link"]}" target="_blank" style="color:#e8eaf0;text-decoration:none">{item["title"]}</a> '
                f'<span style="color:#8892b0;font-size:0.75rem">— {item["publisher"]} · {date_str}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No recent news available.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — STOCKTWITS FEED
# ══════════════════════════════════════════════════════════════════════════════
with tab_tweets:
    st.title("StockTwits Feed")
    st.caption("Top posts today ranked by likes · up to 20 per ticker · data via StockTwits")

    default_tickers = ", ".join(vdf["ticker"].tolist()) if not vdf.empty else ""
    twit_input = st.text_area(
        "Tickers (comma-separated)",
        value=default_tickers,
        placeholder="AAPL, TSLA, NVDA",
        height=68,
    )
    fetch_btn = st.button("Fetch Posts", type="primary")

    if fetch_btn and twit_input.strip():
        twit_tickers = [t.strip().upper() for t in twit_input.split(",") if t.strip()]

        for tk in twit_tickers:
            st.markdown(f"### ${tk}")
            with st.spinner(f"Loading {tk}…"):
                posts = fetch_stocktwits(tk)

            if not posts:
                st.caption(f"No posts found for ${tk} today (StockTwits may not cover this symbol or no activity yet).")
                continue

            for p in posts:
                sentiment = p["sentiment"]
                if sentiment == "Bullish":
                    badge = '<span class="badge-bull">▲ Bullish</span>'
                elif sentiment == "Bearish":
                    badge = '<span class="badge-bear">▼ Bearish</span>'
                else:
                    badge = '<span class="badge-neutral">— Neutral</span>'

                time_str = p["created_at"].strftime("%I:%M %p")
                likes_icon = "❤️" if p["likes"] > 0 else "🤍"
                st.markdown(
                    f'<div class="tweet-card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">'
                    f'<span style="font-weight:600;color:#e8eaf0">@{p["username"]}</span>'
                    f'<span>{badge}</span>'
                    f'</div>'
                    f'<div style="color:#c8cfe8;line-height:1.5">{p["body"]}</div>'
                    f'<div class="tweet-meta">'
                    f'{likes_icon} {p["likes"]} likes &nbsp;·&nbsp; {time_str} &nbsp;·&nbsp; '
                    f'<a href="{p["url"]}" target="_blank" style="color:#8892b0">view on StockTwits</a>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
    elif not fetch_btn:
        st.info("Enter tickers above and click **Fetch Posts** to load today's StockTwits activity.", icon="ℹ️")
