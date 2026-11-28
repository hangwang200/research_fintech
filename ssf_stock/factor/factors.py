"""Build stock-quarter factor panel and compare SSF holdings / entries / exits vs market."""
import pandas as pd, numpy as np, sys, os, glob, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
S = sys.argv[1]
D = f"{S}/data"
h = pd.read_pickle(f"{S}/hist.pkl")
h = h.rename(columns={"股票代码": "code", "股票简称": "name", "持股变化": "act", "持股变动比例": "chg_pct"})
QS = sorted(h.q.unique())
ALLQ = pd.date_range("2023-09-30", "2026-09-30", freq="QE").strftime("%Y%m%d").tolist()

# ---------------- fundamentals (full universe) ----------------
fund = []
for q in ALLQ:
    y = pd.read_pickle(f"{D}/yjbb_{q}.pkl")
    y = y.rename(columns={"股票代码": "code", "股票简称": "fname", "每股收益": "eps", "营业总收入-同比增长": "rev_g",
                          "净利润-净利润": "np", "净利润-同比增长": "np_g", "每股净资产": "bps", "净资产收益率": "roe",
                          "每股经营现金流量": "ocfps", "销售毛利率": "gm", "所处行业": "ind", "营业总收入-营业总收入": "rev"})
    y["q"] = q
    fund.append(y[["code", "fname", "q", "eps", "rev", "rev_g", "np", "np_g", "bps", "roe", "ocfps", "gm", "ind"]])
fund = pd.concat(fund).drop_duplicates(["code", "q"])
fund = fund[fund.code.str[:1].isin(list("036"))]
for c in ["eps", "rev", "rev_g", "np", "np_g", "bps", "roe", "ocfps", "gm"]:
    fund[c] = pd.to_numeric(fund[c], errors="coerce")
qn = fund.q.str[4:6].map({"03": 1, "06": 2, "09": 3, "12": 4})
fund["roe_ann"] = fund.roe * 4 / qn
fund["eps_ann"] = fund.eps * 4 / qn
fund["shares"] = fund.np / fund.eps.replace(0, np.nan)
fund["cash_q"] = fund.ocfps / fund.eps.replace(0, np.nan)      # OCF / EPS
fund["is_fin"] = fund.ind.isin(["银行", "证券", "保险", "多元金融"])
# latest industry per code
IND = fund.sort_values("q").groupby("code")["ind"].last()

# dividends: cash dividend yield from annual plan
div = []
for f in glob.glob(f"{D}/fhps_*.pkl"):
    x = pd.read_pickle(f); yr = os.path.basename(f)[5:13]
    x = x.rename(columns={"代码": "code"})
    col = [c for c in x.columns if "股息率" in c]
    x["dy"] = pd.to_numeric(x[col[0]], errors="coerce") if col else np.nan
    x["yr"] = yr
    div.append(x[["code", "yr", "dy"]])
div = pd.concat(div)
dy_ann = div[div.yr.str.endswith("1231")].groupby("code")["dy"].mean() * 100 if div.dy.max() < 1 else div[div.yr.str.endswith("1231")].groupby("code")["dy"].mean()

# ---------------- prices ----------------
px = {}
for f in glob.glob(f"{D}/px_*.pkl"):
    c = os.path.basename(f)[3:9]
    p = pd.read_pickle(f); p.columns = ["date", "close", "amt", "to"]
    p["date"] = pd.to_datetime(p.date); px[c] = p.set_index("date")
print("price files:", len(px))
CLOSE = pd.DataFrame({c: p.close for c, p in px.items()}).sort_index().resample("W-FRI").last().ffill(limit=4)
TO = pd.DataFrame({c: p["to"] for c, p in px.items()}).sort_index().resample("W-FRI").sum(min_count=1)
AMT = pd.DataFrame({c: p.amt for c, p in px.items()}).sort_index().resample("W-FRI").sum(min_count=1)
RET = CLOSE.pct_change(fill_method=None)

def at(qdate, shift_weeks=0):
    """row index of last week <= quarter end, shifted"""
    i = CLOSE.index.searchsorted(pd.Timestamp(qdate), side="right") - 1
    return i + shift_weeks

rows = []
for q in ALLQ:
    i = at(q)
    if i < 26: continue
    r = pd.DataFrame({
        "q": q, "code": CLOSE.columns, "close": CLOSE.iloc[i].values,
        "mom13": (CLOSE.iloc[i] / CLOSE.iloc[i - 13] - 1).values,     # return during the quarter ending q
        "mom26": (CLOSE.iloc[i] / CLOSE.iloc[i - 26] - 1).values,
        "mom52": (CLOSE.iloc[i] / CLOSE.iloc[max(i - 52, 0)] - 1).values,
        "vol26": (RET.iloc[i - 25:i + 1].std() * np.sqrt(52)).values,
        "to13": TO.iloc[i - 12:i + 1].mean().values,
        "amt13": (AMT.iloc[i - 12:i + 1].mean() / 1e8).values,
        "fwd13": (CLOSE.iloc[min(i + 13, len(CLOSE) - 1)] / CLOSE.iloc[i] - 1).values if i + 13 < len(CLOSE) else np.nan,
        "fwd26": (CLOSE.iloc[i + 26] / CLOSE.iloc[i] - 1).values if i + 26 < len(CLOSE) else np.nan,
    })
    rows.append(r)
pxp = pd.concat(rows)

P = pxp.merge(fund, on=["code", "q"], how="left")
P["mcap"] = P.close * P.shares / 1e8           # 亿 (qfq price -> approx)
P["pb"] = P.close / P.bps.where(P.bps > 0)
P["pe"] = P.close / P.eps_ann.where(P.eps_ann > 0)
P["ep"] = P.eps_ann / P.close                   # earnings yield (handles losses)
P["bp"] = P.bps / P.close
P["dy"] = P.code.map(dy_ann).fillna(0)
P["lnmcap"] = np.log(P.mcap.where(P.mcap > 0))
P["loss"] = (P.eps_ann < 0).astype(float)
P["ind"] = P["ind"].fillna(P.code.map(IND))

# SSF status
held = h[["code", "q", "act", "chg_pct", "mv", "持有基金家数"]]
P = P.merge(held, on=["code", "q"], how="left")
P["held"] = P.act.notna().astype(int)
# previous-quarter status
prevq = dict(zip(ALLQ[1:], ALLQ[:-1]))
prev = P[["code", "q", "held"]].copy(); prev["q"] = prev.q.map(prevq)   # row at q+1 -> labelled q, i.e. held next quarter
P = P.merge(prev.rename(columns={"held": "held_next"}), on=["code", "q"], how="left")
# weights: control sample represents all never-held stocks
ctrl = set(pd.read_csv(f"{S}/control.csv", dtype=str).iloc[:, 0])
ever = set(h.code)
P = P[P.code.isin(ctrl | ever)]
P["w"] = np.where(P.code.isin(ctrl), 3479 / 800, 1.0)
P.to_pickle(f"{S}/panel.pkl")
print(P.shape)
