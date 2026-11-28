"""跟投有效性拆分: 不同信号组合在披露后未来 1/2 个季度的超额收益.
用法: python fwd.py <DIR>   (需要先跑 factors.py 生成 panel.pkl)
"""
import pandas as pd, numpy as np, sys, glob, os, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
S = sys.argv[1]
P = pd.read_pickle(f"{S}/panel.pkl")
QS = sorted(P[P.held == 1].q.unique())
P = P[P.q.isin(QS)].copy()

# ---------- prices (common Friday calendar) ----------
px = {}
for f in glob.glob(f"{S}/data/px_*.pkl"):
    p = pd.read_pickle(f); p.columns = ["date", "close", "amt", "to"]
    px[os.path.basename(f)[3:9]] = p.set_index(pd.to_datetime(p.date)).close
CLOSE = pd.DataFrame(px).sort_index().resample("W-FRI").last().ffill(limit=4)
LAST = CLOSE.index[-1]

# 披露截止日: Q1/Q3 报告 4/30, 10/31; 中报 8/31; 年报 次年 4/30
def disclose(q):
    y, m = int(q[:4]), q[4:6]
    return pd.Timestamp({"03": f"{y}-04-30", "06": f"{y}-08-31", "09": f"{y}-10-31", "12": f"{y+1}-04-30"}[m])

def fwd_ret(start, weeks):
    i = CLOSE.index.searchsorted(start, side="right") - 1
    if i + weeks >= len(CLOSE): return pd.Series(np.nan, index=CLOSE.columns)
    return CLOSE.iloc[i + weeks] / CLOSE.iloc[i] - 1

rows = []
for q in QS:
    for base, t0 in [("季末", pd.Timestamp(q)), ("披露日", disclose(q))]:
        for wk, lab in [(13, "1Q"), (26, "2Q")]:
            r = fwd_ret(t0, wk).rename("r").reset_index().rename(columns={"index": "code"})
            r["q"], r["base"], r["h"] = q, base, lab
            rows.append(r)
R = pd.concat(rows)
R = R.pivot_table(index=["code", "q"], columns=["base", "h"], values="r")
R.columns = [f"r_{b}_{h}" for b, h in R.columns]
P = P.merge(R.reset_index(), on=["code", "q"], how="left")
RCOLS = [c for c in P.columns if c.startswith("r_")]

# ---------- excess returns: vs market (weighted mean) and vs industry (weighted mean) ----------
for c in RCOLS:
    m = P.groupby("q").apply(lambda g: np.average(g[c].dropna(), weights=g.loc[g[c].notna(), "w"]) if g[c].notna().any() else np.nan)
    P["xm" + c[1:]] = P[c] - P.q.map(m)
    ind = P.dropna(subset=[c]).groupby(["q", "ind"]).apply(lambda g: np.average(g[c], weights=g.w)).rename("im")
    P = P.merge(ind.rename("im_" + c).reset_index(), on=["q", "ind"], how="left")
    P["xi" + c[1:]] = P[c] - P["im_" + c]

# 特征匹配基准: 同季度 × 市值五分位 × EP三分位 的加权均值 (剔除风格: 小盘/价值)
P["sz_b"] = P.groupby("q").mcap.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
P["ep_b"] = P.groupby("q").ep.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
for c in RCOLS:
    cm = P.dropna(subset=[c, "sz_b", "ep_b"]).groupby(["q", "sz_b", "ep_b"]).apply(
        lambda g: np.average(g[c], weights=g.w)).rename("cm_" + c).reset_index()
    P = P.merge(cm, on=["q", "sz_b", "ep_b"], how="left")
    P["xs" + c[1:]] = P[c] - P["cm_" + c]

# ---------- signal definitions (all known at quarter-end q, no look-ahead) ----------
P = P.sort_values(["code", "q"])
qi = {q: i for i, q in enumerate(QS)}; P["qi"] = P.q.map(qi)
# consecutive quarters held up to and including q
def streak(s):
    out, k = [], 0
    for v in s: k = k + 1 if v == 1 else 0; out.append(k)
    return out
full = P.pivot_table(index="code", columns="qi", values="held", aggfunc="max").reindex(columns=range(len(QS))).fillna(0)
st = full.apply(lambda r: pd.Series(streak(r.values), index=r.index), axis=1).stack().rename("streak").reset_index()
P = P.merge(st, on=["code", "qi"], how="left")
prev = full.shift(1, axis=1).stack().rename("held_prev").reset_index()
P = P.merge(prev, on=["code", "qi"], how="left")
P["own"] = P.mv / P.mcap                                # 持股占总市值
P["mv_rank"] = P[P.held == 1].groupby("q").mv.rank(pct=True)
H = P.held == 1
entry = H & (P.held_prev == 0)
exit_ = (P.held == 0) & (P.held_prev == 1)
core = H & (P.streak >= 4)              # 已连续持有 ≥4 季 (q 时点可知)
add = P.act == "增仓"; cut = P.act == "减仓"
qv = (P.groupby("q").ep.rank(pct=True) > 0.5) & (P.groupby("q").roe_ann.rank(pct=True) > 0.5)
big_entry_mv = entry & (P.mv >= 5)      # 新进持仓市值 ≥5亿
big_entry_top = entry & (P.mv_rank >= 0.8)
big_entry_own = entry & (P.own >= 0.02)
multi_entry = entry & (P["持有基金家数"] >= 2)

G = {
    "A 全部持仓": H,
    "B 核心仓(连续≥4季)": core,
    "B1 核心仓·增仓": core & add,
    "B2 核心仓·大幅增仓(≥30%)": core & add & (P.chg_pct >= 30),
    "B3 核心仓·减仓": core & cut,
    "B4 核心仓·不变": core & (P.act == "不变"),
    "C 非核心·增仓": H & ~core & add,
    "D 新进(全部)": entry,
    "D1 新进·市值≥5亿": big_entry_mv,
    "D2 新进·当季持仓市值前20%": big_entry_top,
    "D3 新进·持股≥总市值2%": big_entry_own,
    "D4 新进·≥2个社保组合": multi_entry,
    "D5 新进·小仓位(<1亿)": entry & (P.mv < 1),
    "D6 新进·质量价值(EP&ROE>中位)": entry & qv,
    "D7 新进·大仓位(≥5亿)·质量价值": big_entry_mv & qv,
    "E 减仓": H & cut,
    "F 退出": exit_,
}

def summarize(col):
    out = []
    for name, mask in G.items():
        d = P.loc[mask & P[col].notna(), ["q", col]]
        if len(d) == 0: out.append((name, 0, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
        qm = d.groupby("q")[col].mean()          # 每季度等权组合
        t = qm.mean() / (qm.std(ddof=1) / np.sqrt(len(qm))) if len(qm) > 2 else np.nan
        out.append((name, len(d), d[col].mean(), d[col].median(), (d[col] > 0).mean(), (qm > 0).mean(), t, len(qm)))
    return pd.DataFrame(out, columns=["组", "样本", "均值", "中位数", "个股胜率", "季度胜率", "t(按季)", "季数"]).set_index("组")

allres = {}
for col in ["xm_披露日_1Q", "xm_披露日_2Q", "xi_披露日_2Q", "xm_季末_2Q", "xs_披露日_1Q", "xs_披露日_2Q"]:
    t = summarize(col); allres[col] = t
    print(f"\n===== {col}  (xm=相对全市场, xi=相对同行业, xs=相对同市值×EP组合; 披露日=按法定披露截止日买入) =====")
    print(t.round(3).to_string())
pd.concat(allres).to_csv(f"{S}/t10_follow.csv", encoding="utf-8-sig")

# 每季度明细: 关键组 披露日后 2Q 超额
print("\n===== 每季度明细: 披露日后2个季度 相对同市值×EP组合超额 (等权) =====")
det = pd.DataFrame({k: P[G[k]].groupby("q")["xs_披露日_2Q"].mean() for k in
                    ["A 全部持仓", "B1 核心仓·增仓", "B2 核心仓·大幅增仓(≥30%)", "D 新进(全部)", "D1 新进·市值≥5亿",
                     "D3 新进·持股≥总市值2%", "D6 新进·质量价值(EP&ROE>中位)", "F 退出"]})
print(det.round(3).to_string()); det.to_csv(f"{S}/t10_follow_by_q.csv", encoding="utf-8-sig")

# 新进仓位大小单调性: 按新进持仓市值五分位
e = P[entry & P["xm_披露日_2Q"].notna()].copy()
e["mv_q"] = e.groupby("q").mv.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)) + 1
print("\n===== 新进仓位市值五分位 → 披露后2Q超额 =====")
print(e.groupby("mv_q").agg(n=("mv", "size"), mv中位亿=("mv", "median"), 超额均值=("xm_披露日_2Q", "mean"),
                            超额中位=("xm_披露日_2Q", "median"), 风格调整=("xs_披露日_2Q", "mean"), 行业调整=("xi_披露日_2Q", "mean"),
                            胜率=("xm_披露日_2Q", lambda s: (s > 0).mean())).round(3).to_string())
k = P[core & add & P["xm_披露日_2Q"].notna()].copy()
k["c_q"] = pd.cut(k.chg_pct, [0, 10, 30, 100, 1e4], labels=["0-10%", "10-30%", "30-100%", ">100%"])
print("\n===== 核心仓增仓幅度 → 披露后2Q超额 =====")
print(k.groupby("c_q").agg(n=("mv", "size"), 超额均值=("xm_披露日_2Q", "mean"), 超额中位=("xm_披露日_2Q", "median"),
                           行业调整=("xi_披露日_2Q", "mean"), 胜率=("xm_披露日_2Q", lambda s: (s > 0).mean())).round(3).to_string())
print("\n价格数据截至", LAST.date(), "; 披露日后2Q 可计算的最后报告期:",
      P.loc[P["xm_披露日_2Q"].notna(), "q"].max())

# 保存带信号与远期收益的个股明细, 供后续查询
P.assign(**{k.split(" ")[0]: v for k, v in G.items()}).to_pickle(f"{S}/fwd_panel.pkl")
