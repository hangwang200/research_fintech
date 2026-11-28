"""按社保组合编号拆分: 各组合/系列 的持仓、核心仓、大幅加仓、新进 在公告日后 2Q / 3Q / 1Y 的超额收益.
用法: python ssf_port.py <DIR>
依赖: data/gdfx_*.pkl (fetch_gdfx.py), data/px_*.pkl, fwd_panel.pkl (fwd.py)
基准: xm = 相对全市场加权均值; xs = 相对同季度 同市值五分位×EP三分位 组合
买入点: 公告日之后第一个周五收盘 (公告日=该股定期报告实际披露日)
"""
import pandas as pd, numpy as np, sys, glob, os, re, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
S = sys.argv[1]
OUT = []
def show(title, df):
    s = f"\n===== {title} =====\n{df.to_string()}"; print(s); OUT.append(s)

# ---------------- 1. 组合持仓明细 ----------------
CN = dict(zip("零〇一二三四五六七八九", "00123456789"))
def parse(name):
    m = re.search(r"社保基金(划转)?([零〇一二三四五六七八九\d]+)组合", name)
    if not m: return None, None, None
    num = "".join(CN.get(ch, ch) for ch in m.group(2))
    mgr = name.split("-")[0] if "-" in name else ""
    if m.group(1): series = "划转"
    elif len(num) == 3: series = f"{num[0]}xx"
    else: series = "基本养老(4-5位)"
    return num, series, mgr
rows = []
for f in sorted(glob.glob(f"{S}/data/gdfx_*.pkl")):
    g = pd.read_pickle(f)
    g = g[g["股东名称"].str.contains("社保基金", na=False)].copy()
    rows.append(g)
G = pd.concat(rows, ignore_index=True)
G[["pid", "series", "mgr"]] = pd.DataFrame(G["股东名称"].map(parse).tolist(), index=G.index)
G = G[G.pid.notna()].copy()
G = G.rename(columns={"股票代码": "code", "股票简称": "name", "期末持股-数量": "shares", "期末持股-数量变化比例": "chg",
                      "期末持股-持股变动": "act", "期末持股-流通市值": "mv"})
G["q"] = pd.to_datetime(G["报告期"]).dt.strftime("%Y%m%d")
G["ann"] = pd.to_datetime(G["公告日"])
G["mv"] = G.mv / 1e8
G = G[G.code.str[:1].isin(list("036"))]
QS = sorted(G.q.unique()); qi = {q: i for i, q in enumerate(QS)}; G["qi"] = G.q.map(qi)
print("rows", len(G), "portfolios", G.pid.nunique(), "quarters", QS[0], "-", QS[-1])
print(G.act.value_counts().to_dict())

# 组合内连续持有季数 (截至当季, 无前视)
G = G.sort_values(["pid", "code", "qi"])
G["streak"] = 1
prev = G.groupby(["pid", "code"]).qi.shift()
brk = (G.qi - prev != 1)
G["blk"] = brk.groupby([G.pid, G.code]).cumsum()
G["streak"] = G.groupby(["pid", "code", "blk"]).cumcount() + 1
G["core"] = G.streak >= 4
G["big_add"] = (G.act == "增加") & (G.chg >= 0.3)
G["new"] = G.act == "新进"

# ---------------- 2. 价格 & 基准 ----------------
px = {}
for f in glob.glob(f"{S}/data/px_*.pkl"):
    p = pd.read_pickle(f); p.columns = ["date", "close", "amt", "to"]
    px[os.path.basename(f)[3:9]] = p.set_index(pd.to_datetime(p.date)).close
CLOSE = pd.DataFrame(px).sort_index().resample("W-FRI").last().ffill(limit=4)
FP = pd.read_pickle(f"{S}/fwd_panel.pkl")[["code", "q", "w", "sz_b", "ep_b", "mcap"]]
W = FP.drop_duplicates("code").set_index("code").w.reindex(CLOSE.columns)
UNIV = W.notna()
H = {"2Q": 26, "3Q": 39, "1Y": 52}
G = G.merge(FP.drop(columns="mcap"), on=["code", "q"], how="left")
G["si"] = CLOSE.index.searchsorted(G.ann)          # 公告日后第一个周五
missing = sorted(set(G.code) - set(CLOSE.columns))
print("no price:", len(missing))

cache = {}
for (q, si), idx in G.groupby(["q", "si"]).groups.items():
    b = FP[FP.q == q].set_index("code")
    for h, k in H.items():
        if si + k >= len(CLOSE): continue
        r = CLOSE.iloc[si + k] / CLOSE.iloc[si] - 1
        ok = r.notna() & UNIV
        mk = np.average(r[ok], weights=W[ok])
        bb = b.join(r.rename("r"), how="inner").dropna(subset=["r", "sz_b", "ep_b"])
        bm = bb.groupby(["sz_b", "ep_b"]).apply(lambda x: np.average(x.r, weights=x.w))
        cc = bb.dropna(subset=["mcap"]); mkc = np.average(cc.r, weights=cc.w * cc.mcap)   # 市值加权全市场
        cache[(q, si, h)] = (r, mk, bm, mkc)
for h in H:
    G[f"r_{h}"] = np.nan; G[f"xm_{h}"] = np.nan; G[f"xs_{h}"] = np.nan; G[f"xc_{h}"] = np.nan
for (q, si), idx in G.groupby(["q", "si"]).groups.items():
    for h in H:
        if (q, si, h) not in cache: continue
        r, mk, bm, mkc = cache[(q, si, h)]
        sub = G.loc[idx]
        rr = sub.code.map(r)
        G.loc[idx, f"r_{h}"] = rr
        G.loc[idx, f"xm_{h}"] = rr - mk
        G.loc[idx, f"xc_{h}"] = rr - mkc
        key = list(zip(sub.sz_b, sub.ep_b))
        G.loc[idx, f"xs_{h}"] = rr - pd.Series([bm.get(k_, np.nan) for k_ in key], index=idx)
G.to_pickle(f"{S}/port_panel.pkl")

# ---------------- 3. 统计函数 ----------------
def stat(d, col):
    d = d[d[col].notna()]
    if len(d) == 0: return pd.Series({"n": 0})
    qm = d.groupby("q")[col].mean()
    t = qm.mean() / (qm.std(ddof=1) / np.sqrt(len(qm))) if len(qm) > 2 and qm.std() > 0 else np.nan
    return pd.Series({"n": len(d), "均值": qm.mean(), "个股中位": d[col].median(), "个股胜率": (d[col] > 0).mean(),
                      "季度胜率": (qm > 0).mean(), "t(按季)": t, "季数": len(qm)})

GROUPS = {"全部持仓": lambda d: d, "核心仓(组合内连续≥4季)": lambda d: d[d.core],
          "核心仓·大幅加仓(≥30%)": lambda d: d[d.core & d.big_add], "大幅加仓(≥30%,含非核心)": lambda d: d[d.big_add],
          "新进": lambda d: d[d.new], "减少": lambda d: d[d.act == "减少"]}

# ---- 3a 全体社保 by 分组 × 期限 × 基准
tab = {}
for gname, fn in GROUPS.items():
    for h in H:
        for b in ["xm", "xc", "xs"]:
            tab[(gname, h, b)] = stat(fn(G), f"{b}_{h}")
t3a = pd.DataFrame(tab).T.round(3); show("全体社保组合: 分组 × 期限 (xm=全市场等权, xc=全市场市值加权, xs=同风格)", t3a)

# ---- 3b 系列 × 分组, 1Y & 2Q 相对全市场
rows = {}
for s, d in G.groupby("series"):
    for gname in ["全部持仓", "核心仓(组合内连续≥4季)", "核心仓·大幅加仓(≥30%)", "新进"]:
        dd = GROUPS[gname](d)
        for h in ["2Q", "1Y"]:
            st = stat(dd, f"xm_{h}"); st2 = stat(dd, f"xs_{h}"); st3 = stat(dd, f"xc_{h}")
            rows[(s, gname, h)] = {"n": st.get("n"), "超额(等权)": st.get("均值"), "t": st.get("t(按季)"),
                                   "超额(市值加权)": st3.get("均值"), "t_c": st3.get("t(按季)"),
                                   "季度胜率": st.get("季度胜率"), "超额(同风格)": st2.get("均值"), "t_s": st2.get("t(按季)")}
t3b = pd.DataFrame(rows).T.round(3); show("系列 × 分组 (2Q / 1Y)", t3b)

# ---- 3c 单组合: 持仓样本 ≥40, 1Y 和 2Q
rows = {}
for pid, d in G.groupby("pid"):
    if d.xm_2Q.notna().sum() < 40: continue
    r = {"series": d.series.iloc[0], "管理人": d.mgr.iloc[0], "持股数/季": round(len(d) / d.q.nunique(), 1),
         "持有季中位": d.groupby("code").size().median()}
    for h in ["2Q", "1Y"]:
        a = stat(d, f"xm_{h}"); b = stat(d, f"xs_{h}"); c = stat(d, f"xc_{h}")
        r.update({f"n_{h}": a.get("n"), f"全市场_{h}": a.get("均值"), f"t_{h}": a.get("t(按季)"), f"季胜_{h}": a.get("季度胜率"),
                  f"市值加权_{h}": c.get("均值"), f"tc_{h}": c.get("t(按季)"),
                  f"同风格_{h}": b.get("均值"), f"ts_{h}": b.get("t(按季)")})
    rows[pid] = r
t3c = pd.DataFrame(rows).T.sort_values("全市场_1Y", ascending=False)
for c in t3c.columns:
    if c not in ("series", "管理人"): t3c[c] = pd.to_numeric(t3c[c]).round(3)
show("单组合排名 (持仓样本≥40; 按 1Y 全市场超额排序)", t3c)
n_sig = ((t3c.tc_1Y > 2).sum(), (t3c.tc_1Y < -2).sum(), (t3c.ts_1Y > 2).sum(), (t3c.ts_1Y < -2).sum(), len(t3c))
OUT.append(f"\n|t|>2 个数: 1Y市值加权 正{n_sig[0]} 负{n_sig[1]}; 1Y同风格 正{n_sig[2]} 负{n_sig[3]}; 组合数 {n_sig[4]} (随机预期各约 {0.025*n_sig[4]:.1f})")
print(OUT[-1])

# ---- 3d 持续性: 前半段 vs 后半段 组合超额的秩相关 (检验是否存在稳定选股能力)
half1, half2 = QS[:len(QS)//2], QS[len(QS)//2:]
for h in ["2Q", "1Y"]:
    for b in ["xm", "xc", "xs"]:
        a = G[G.q.isin(half1)].groupby("pid")[f"{b}_{h}"].agg(["mean", "count"])
        c = G[G.q.isin(half2)].groupby("pid")[f"{b}_{h}"].agg(["mean", "count"])
        j = a.join(c, lsuffix="_1", rsuffix="_2").dropna()
        j = j[(j.count_1 >= 15) & (j.count_2 >= 15)]
        rho = j.mean_1.rank().corr(j.mean_2.rank()) if len(j) > 5 else np.nan
        s = f"持续性 {b}_{h}: 前半({half1[0]}-{half1[-1]}) vs 后半({half2[0]}-{half2[-1]}) 组合超额秩相关 = {rho:.2f}, 组合数 {len(j)}"
        print(s); OUT.append(s)

# ---- 3e 核心仓·大幅加仓 明细 (1Y 可计算)
det = G[G.core & G.big_add].sort_values(["q", "xm_1Y"])[["q", "pid", "series", "code", "name", "streak", "chg", "mv", "ann", "r_2Q", "xm_2Q", "xc_2Q", "r_1Y", "xm_1Y", "xc_1Y", "xs_1Y"]]
det.to_csv(f"{S}/t12_core_bigadd_detail.csv", index=False, encoding="utf-8-sig")
t3a.to_csv(f"{S}/t12_groups.csv", encoding="utf-8-sig"); t3b.to_csv(f"{S}/t12_series.csv", encoding="utf-8-sig")
t3c.to_csv(f"{S}/t12_portfolios.csv", encoding="utf-8-sig")
open(f"{S}/out_port.txt", "w", encoding="utf-8").write("\n".join(OUT))
