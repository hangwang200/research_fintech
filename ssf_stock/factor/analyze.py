import pandas as pd, numpy as np, sys, warnings
import npstats as stats
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
S = sys.argv[1]
P = pd.read_pickle(f"{S}/panel.pkl")
QS = sorted(P[P.held == 1].q.unique())
P = P[P.q.isin(QS)].copy()
FACT = ["lnmcap", "pb", "pe", "ep", "bp", "roe_ann", "rev_g", "np_g", "gm", "cash_q", "dy", "loss",
        "mom13", "mom26", "mom52", "vol26", "to13", "amt13"]

def wq(x, w, qs=(0.5,)):
    m = x.notna(); x, w = x[m].values, w[m].values
    if len(x) == 0: return [np.nan] * len(qs)
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w) / w.sum()
    return [x[np.searchsorted(c, qq)] for qq in qs]

def winsor(s):
    lo, hi = s.quantile([.01, .99]); return s.clip(lo, hi)

# ---- rank-normalise each factor cross-sectionally (weighted pct rank approx by unweighted within q) ----
for f in FACT:
    P[f + "_r"] = P.groupby("q")[f].rank(pct=True)

# ===== 1. held vs not-held medians, pooled over quarters =====
print("\n===== 1. Factor medians: SSF-held vs market (weighted), pooled 23Q4-26Q3")
out = []
for f in FACT:
    a = P[P.held == 1]; b = P[P.held == 0]
    ma = wq(a[f], a.w)[0]; mb = wq(b[f], b.w)[0]
    # mean percentile rank of held stocks within market (0.5 = neutral)
    out.append((f, ma, mb, a[f + "_r"].mean()))
t1 = pd.DataFrame(out, columns=["factor", "SSF_med", "mkt_med", "SSF_avg_pctrank"]).round(3)
print(t1.to_string(index=False))
t1.to_csv(f"{S}/t1_held_vs_mkt.csv", index=False)

# ===== 2. New entries: characteristics at prior quarter-end (pre-buy) and during the buying quarter =====
print("\n===== 2. New entries (新进/首次出现) – percentile rank in market")
P = P.sort_values(["code", "q"])
qi = {q: i for i, q in enumerate(QS)}
P["qi"] = P.q.map(qi)
lag = P[["code", "qi"] + FACT + [f + "_r" for f in FACT] + ["held"]].copy(); lag["qi"] += 1
P = P.merge(lag, on=["code", "qi"], how="left", suffixes=("", "_L1"))
entry = P[(P.held == 1) & (P.held_L1 == 0)]
exitq = P[(P.held == 0) & (P.held_L1 == 1)]
keep = P[(P.held == 1) & (P.held_L1 == 1)]
print("n entry", len(entry), "n exit", len(exitq), "n kept", len(keep))
rows = []
for f in FACT:
    rows.append((f, entry[f + "_r_L1"].mean(), entry[f + "_r"].mean(), exitq[f + "_r_L1"].mean(), exitq[f + "_r"].mean(), keep[f + "_r"].mean()))
t2 = pd.DataFrame(rows, columns=["factor", "entry_pre(q-1)", "entry_at_q", "exit_pre(q-1)", "exit_at_q", "kept_at_q"]).round(3)
print(t2.to_string(index=False))
t2.to_csv(f"{S}/t2_entry_exit.csv", index=False)

# ===== 3. Univariate & multivariate logit: P(held), P(entry | not held at q-1) =====
def logit(df, y, X, w=None, label=""):
    d = df[[y] + X + (["w"] if w else [])].dropna()
    Xs = (d[X] - d[X].mean()) / d[X].std()
    Xc = np.column_stack([np.ones(len(Xs)), Xs.values])
    b, se = stats.glm_logit(d[y].values, Xc, d["w"].values if w else None)
    r = pd.DataFrame({"coef(std)": b[1:], "z": b[1:] / se[1:]}, index=X).round(3)
    print(f"\n--- logit {label}: n={len(d)}"); print(r.sort_values("z", key=abs, ascending=False).to_string())
    return r
XF = ["lnmcap", "bp", "ep", "roe_ann", "rev_g_r", "np_g_r", "gm", "cash_q_r", "dy", "mom26_r", "vol26_r", "to13_r"]
P["dy"] = P["dy"].fillna(0)
nonfin = P[~P.is_fin.fillna(False).astype(bool)]
print("\n===== 3. Logistic regressions (non-financials, standardized, quarter-pooled)")
r_held = logit(nonfin, "held", XF, w=True, label="held (level)")
cand = nonfin[nonfin.held_L1 == 0].copy(); cand["entry"] = cand.held
XF_L = ["lnmcap_L1", "bp_L1", "ep_L1", "roe_ann_L1", "rev_g_r_L1", "np_g_r_L1", "gm_L1", "cash_q_r_L1", "mom26_r_L1", "vol26_r_L1", "to13_r_L1", "mom13_r"]
r_entry = logit(cand, "entry", XF_L, w=True, label="entry next quarter (pre-buy factors + same-quarter return mom13)")
held_prev = nonfin[nonfin.held_L1 == 1].copy(); held_prev["exit"] = 1 - held_prev.held
r_exit = logit(held_prev, "exit", ["lnmcap_L1", "bp_L1", "ep_L1", "roe_ann_L1", "np_g_r_L1", "mom26_r_L1", "mom13_r", "vol26_r_L1"], label="exit (given held at q-1)")
pd.concat({"held": r_held, "entry": r_entry, "exit": r_exit}).to_csv(f"{S}/t3_logit.csv")

# AUC of each single factor for held
roc_auc_score = stats.roc_auc_score
print("\n--- single-factor AUC for 'held' (0.5 = no info; <0.5 = SSF prefers low values)")
auc = {}
for f in FACT:
    d = nonfin[[f, "held", "w"]].dropna()
    auc[f] = roc_auc_score(d.held, d[f], sample_weight=d.w)
auc = pd.Series(auc).sort_values(); print(auc.round(3).to_string())
auc.to_csv(f"{S}/t3_auc.csv")

# ===== 4. Increase/decrease vs price move (contrarian?) =====
print("\n===== 4. Position change vs. same-quarter / prior-quarter return (kept positions)")
k = keep.copy()
k["act_n"] = k.act.map({"增仓": 1, "不变": 0, "减仓": -1})
for f in ["mom13", "mom13_L1", "mom52", "pb_r", "ep_r"]:
    d = k[[f, "chg_pct"]].dropna()
    rho = stats.spearmanr(d[f], d.chg_pct)
    print(f"spearman(chg_pct, {f}) = {rho.statistic:.3f} p={rho.pvalue:.1e} n={len(d)}")
print(k.groupby("act")[["mom13", "mom13_L1", "mom52"]].median().round(3).to_string())
k["mom13_bin"] = pd.qcut(k.mom13_r, 5, labels=["Q1低", "Q2", "Q3", "Q4", "Q5高"])
t4 = pd.crosstab(k.mom13_bin, k.act, normalize="index").round(3)
print(t4.to_string()); t4.to_csv(f"{S}/t4_act_by_mom.csv")
print(k.groupby("mom13_bin")["chg_pct"].median().round(1).to_string())

# ===== 5. Forward performance of entries / holdings vs market =====
print("\n===== 5. Forward 13w/26w return after quarter-end (excess vs weighted market median)")
res = []
for q in QS:
    m = P[P.q == q]
    mk13 = np.average(m.fwd13.dropna(), weights=m.loc[m.fwd13.notna(), "w"]) if m.fwd13.notna().any() else np.nan
    mk26 = np.average(m.fwd26.dropna(), weights=m.loc[m.fwd26.notna(), "w"]) if m.fwd26.notna().any() else np.nan
    for grp, g in [("all_held", m[m.held == 1]), ("entry", m[(m.held == 1) & (m.held_L1 == 0)]),
                   ("increase", m[m.act == "增仓"]), ("decrease", m[m.act == "减仓"]),
                   ("exit", m[(m.held == 0) & (m.held_L1 == 1)])]:
        res.append((q, grp, len(g), g.fwd13.mean() - mk13, g.fwd26.mean() - mk26))
t5 = pd.DataFrame(res, columns=["q", "grp", "n", "ex13", "ex26"])
print(t5.pivot(index="q", columns="grp", values="ex13").round(3).to_string())
print(t5.groupby("grp")[["ex13", "ex26"]].agg(["mean", lambda s: (s > 0).mean()]).round(3).to_string())
# t-stat across quarters
for g in t5.grp.unique():
    s = t5[t5.grp == g].ex13.dropna(); print(g, "ex13 mean %.3f t=%.2f" % (s.mean(), s.mean() / s.std() * np.sqrt(len(s))))
t5.to_csv(f"{S}/t5_forward.csv", index=False)
# return in entry quarter itself (were they buying dips?)
print("\nentry-quarter return vs market (mom13 excess):")
for q in QS[1:]:
    m = P[P.q == q]; mk = np.average(m.mom13.dropna(), weights=m.loc[m.mom13.notna(), "w"])
    e = m[(m.held == 1) & (m.held_L1 == 0)]; x = m[(m.held == 0) & (m.held_L1 == 1)]
    print(q, "entry %.3f  exit %.3f  mkt %.3f" % (e.mom13.mean() - mk, x.mom13.mean() - mk, mk))

# ===== 6. Industry =====
print("\n===== 6. Industry: SSF MV share vs market cap share; counts")
last = P[P.q == QS[-1]]
first = P[P.q == QS[0]]
def indtab(m):
    a = m[m.held == 1].groupby("ind").agg(n=("code", "size"), mv=("mv", "sum"))
    mk = m.assign(cw=m.mcap * m.w).groupby("ind").agg(n_mkt=("w", "sum"), mcap=("cw", "sum"))
    t = a.join(mk, how="outer").fillna(0)
    t["mv_share"] = t.mv / t.mv.sum(); t["mkt_share"] = t.mcap / t.mcap.sum()
    t["n_share"] = t.n / t.n.sum(); t["n_mkt_share"] = t.n_mkt / t.n_mkt.sum()
    t["ow_mv"] = t.mv_share - t.mkt_share
    return t.sort_values("mv", ascending=False)
ti = indtab(P.assign(mv=P.mv.fillna(0)))  # pooled
print(ti.head(30).round(3).to_string()); ti.to_csv(f"{S}/t6_industry_pooled.csv")
print("\nmost overweighted by count share minus market count share:")
ti["ow_n"] = ti.n_share - ti.n_mkt_share
print(ti.sort_values("ow_n", ascending=False).head(15)[["n", "n_share", "n_mkt_share", "ow_n"]].round(3).to_string())
print(ti.sort_values("ow_n").head(10)[["n", "n_share", "n_mkt_share", "ow_n"]].round(3).to_string())
# industry MV share over time (top 15)
it = P[P.held == 1].pivot_table(index="ind", columns="q", values="mv", aggfunc="sum").fillna(0)
it = it / it.sum()
top = it.mean(1).sort_values(ascending=False).head(18).index
print("\nindustry MV share over time"); print(it.loc[top].round(3).to_string())
it.to_csv(f"{S}/t6_industry_time.csv")
# industry of entries vs exits, last 4 quarters
for lab, g in [("entries", P[(P.held == 1) & (P.held_L1 == 0)]), ("exits", P[(P.held == 0) & (P.held_L1 == 1)])]:
    gg = g[g.q.isin(QS[-4:])]
    print(f"\n{lab} last 4q by industry:", gg.ind.value_counts().head(12).to_dict())

# ===== 7. size buckets and position size =====
print("\n===== 7. Market-cap distribution of holdings (亿)")
hh = P[P.held == 1]
print(pd.cut(hh.mcap, [0, 50, 100, 200, 500, 1000, 3000, 1e6]).value_counts(normalize=True).sort_index().round(3).to_string())
mm = P[P.held == 0]
print(pd.cut(mm.mcap, [0, 50, 100, 200, 500, 1000, 3000, 1e6]).value_counts(normalize=True).sort_index().round(3).to_string())
hh = hh.assign(own=hh.mv / hh.mcap)
print("SSF stake as % of mcap:", hh.own.describe().round(4).to_string())
print("weighted median mcap held (by mv):", wq(hh.mcap, hh.mv.fillna(0))[0])
