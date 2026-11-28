"""日历时间组合: 按信号在公告日后买入, 持有 H 周, 每周等权 (或按社保持仓市值加权) 持有所有在持仓位.
得到周收益序列 → 年化收益 / 年化超额 / 跟踪误差 / 信息比率 / t 值, 无重叠窗口问题.
用法: python calendar_port.py <DIR>   (需要 port_panel.pkl, fwd_panel.pkl, data/px_*.pkl)
"""
import pandas as pd, numpy as np, sys, glob, os, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
S = sys.argv[1]

px = {}
for f in glob.glob(f"{S}/data/px_*.pkl"):
    p = pd.read_pickle(f); p.columns = ["date", "close", "amt", "to"]
    px[os.path.basename(f)[3:9]] = p.set_index(pd.to_datetime(p.date)).close
CLOSE = pd.DataFrame(px).sort_index().resample("W-FRI").last().ffill(limit=4)
RET = CLOSE.pct_change(fill_method=None)
NW = len(RET)

FP = pd.read_pickle(f"{S}/fwd_panel.pkl")[["code", "q", "w", "sz_b", "ep_b", "mcap"]]
W = FP.drop_duplicates("code").set_index("code").w.reindex(CLOSE.columns)

# ---------- 周度基准 ----------
# 季度 q 的市值/风格分组, 适用于 q 公告后 (约 q+1 个月) 到下一季; 简化: 每周使用最近一个已结束季度的分组
QEND = sorted(FP.q.unique())
def q_for_week(d):
    past = [q for q in QEND if pd.Timestamp(q) + pd.Timedelta(days=30) <= d]
    return past[-1] if past else QEND[0]
wk_q = pd.Series([q_for_week(d) for d in RET.index], index=RET.index)
mk_ew, mk_cw = pd.Series(np.nan, index=RET.index), pd.Series(np.nan, index=RET.index)
BUCKET = {}   # (week, sz_b, ep_b) -> ret
for i, d in enumerate(RET.index):
    if i == 0: continue
    b = FP[FP.q == wk_q[d]].set_index("code")
    r = RET.iloc[i].reindex(b.index)
    ok = r.notna()
    mk_ew[d] = np.average(r[ok], weights=b.w[ok])
    okc = ok & b.mcap.notna() & (b.mcap > 0)
    mk_cw[d] = np.average(r[okc], weights=(b.w * b.mcap)[okc])
    bb = b[ok].assign(r=r[ok]).dropna(subset=["sz_b", "ep_b"])
    for k, g in bb.groupby(["sz_b", "ep_b"]):
        BUCKET[(i, *k)] = np.average(g.r, weights=g.w)

# ---------- 信号 ----------
G = pd.read_pickle(f"{S}/port_panel.pkl")   # 组合级明细 (含 core/big_add/new/si)
G = G[G.si.notna()].copy(); G["si"] = G.si.astype(int)
def dedup(d):  # 同一股票同一季度被多个组合同时触发 → 只算一次 (股票级信号)
    return d.sort_values("mv", ascending=False).drop_duplicates(["code", "q"])
SIG = {
    "全部持仓": dedup(G),
    "核心仓(组合内连续≥4季)": dedup(G[G.core]),
    "核心仓·大幅加仓(≥30%)": dedup(G[G.core & G.big_add]),
    "大幅加仓(≥30%)": dedup(G[G.big_add]),
    "新进": dedup(G[G.new]),
    "新进·大仓位(组合持仓≥3亿)": dedup(G[G.new & (G.mv >= 3)]),
    "1xx系列·全部": dedup(G[G.series == "1xx"]),
    "4xx系列·全部": dedup(G[G.series == "4xx"]),
    "5xx系列·全部": dedup(G[G.series == "5xx"]),
    "6xx系列·全部": dedup(G[G.series == "6xx"]),
    "基本养老·全部": dedup(G[G.series == "基本养老(4-5位)"]),
    "5xx系列·核心仓": dedup(G[(G.series == "5xx") & G.core]),
    "组合114·全部": dedup(G[G.pid == "114"]),
    "组合413·全部": dedup(G[G.pid == "413"]),
}

def run(sig, hold, weight="ew"):
    """每周: 在持仓位 = 公告后第一个周五买入 (si) 之后 1..hold 周; 返回 周收益、市场、风格基准"""
    port, bstyle, npos = np.zeros(NW), np.zeros(NW), np.zeros(NW)
    num = np.zeros(NW); den = np.zeros(NW); snum = np.zeros(NW)
    cols = {c: j for j, c in enumerate(CLOSE.columns)}
    R = RET.values
    for code, si, mv, sz, ep in zip(sig.code, sig.si, sig.mv, sig.sz_b, sig.ep_b):
        if code not in cols: continue
        j = cols[code]; wt = 1.0 if weight == "ew" else mv
        for i in range(si + 1, min(si + hold, NW - 1) + 1):
            r = R[i, j]
            if np.isnan(r): continue
            bs = BUCKET.get((i, sz, ep), np.nan)
            num[i] += wt * r; den[i] += wt; npos[i] += 1
            snum[i] += wt * (r - bs if not np.isnan(bs) else 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pr = pd.Series(num / den, index=RET.index); xs = pd.Series(snum / den, index=RET.index)
    m = den > 0
    # 只统计组合持仓数 ≥10 的周, 避免早期仓位太少
    m = m & (npos >= 10)
    return pr[m], xs[m], pd.Series(npos, index=RET.index)[m]

def ann(r):     # 几何年化
    return (1 + r).prod() ** (52 / len(r)) - 1
rows = []
for name, sig in SIG.items():
    for hold, hl in [(26, "持有2Q"), (52, "持有1Y")]:
        for wt in (["ew", "mv"] if name in ("全部持仓",) else ["ew"]):
            pr, xs, npos = run(sig, hold, wt)
            if len(pr) < 26: continue
            ex_cw = pr - mk_cw[pr.index]; ex_ew = pr - mk_ew[pr.index]
            yrs = len(pr) / 52
            def ir(x): return x.mean() / x.std() * np.sqrt(52)
            rows.append({"信号": name, "持有": hl, "加权": "等权" if wt == "ew" else "社保市值加权",
                         "起": pr.index[0].date(), "周数": len(pr), "平均持仓": int(npos.mean()),
                         "组合年化": ann(pr), "市值加权大盘年化": ann(mk_cw[pr.index]), "等权大盘年化": ann(mk_ew[pr.index]),
                         "年化超额_市值加权": ex_cw.mean() * 52, "IR_c": ir(ex_cw), "t_c": ir(ex_cw) * np.sqrt(yrs),
                         "年化超额_等权": ex_ew.mean() * 52, "t_e": ir(ex_ew) * np.sqrt(yrs),
                         "年化超额_同风格": xs.mean() * 52, "t_s": ir(xs) * np.sqrt(yrs),
                         "跟踪误差_c": ex_cw.std() * np.sqrt(52)})
T = pd.DataFrame(rows)
num = T.select_dtypes("number").columns
T[num] = T[num].round(3)
print(T.to_string(index=False))
T.to_csv(f"{S}/t13_calendar.csv", index=False, encoding="utf-8-sig")

# 年度拆分: 全部持仓 等权 持有1Y
pr, xs, _ = run(SIG["全部持仓"], 52)
yr = pd.DataFrame({"组合": pr, "市值加权大盘": mk_cw[pr.index], "等权大盘": mk_ew[pr.index], "同风格超额": xs})
by = yr.groupby(yr.index.year).agg(lambda s: (1 + s).prod() - 1)
by["超额_市值加权"] = by["组合"] - by["市值加权大盘"]; by["超额_等权"] = by["组合"] - by["等权大盘"]
print("\n全部持仓 (等权, 持有1Y) 分年度收益:"); print(by.round(3).to_string())
by.to_csv(f"{S}/t13_calendar_by_year.csv", encoding="utf-8-sig")
