import pandas as pd, numpy as np, sys
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
S = sys.argv[1]; P = pd.read_pickle(f"{S}/panel.pkl")
QS = sorted(P[P.held == 1].q.unique()); P = P[P.q.isin(QS)]
P = P[~P.is_fin.fillna(False).astype(bool)]
print("== P(held) by factor quintile (weighted, non-financial) ==")
out = {}
for f in ["mcap", "ep", "roe_ann", "dy", "rev_g", "gm", "to13", "vol26", "mom26", "pb"]:
    d = P[[f, "held", "w", "q"]].dropna().copy()
    d["b"] = d.groupby("q")[f].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)) + 1
    out[f] = d.groupby("b").apply(lambda g: np.average(g.held, weights=g.w))
t = pd.DataFrame(out).T; t.columns = [f"Q{i}" for i in t.columns]
t["Q5/Q1"] = t.Q5 / t.Q1
print((t).round(3).to_string()); t.to_csv(f"{S}/t8_quintile.csv")
# core vs churn
nq = P[P.held == 1].groupby("code").size()
core = nq[nq >= 8].index; churn = nq[nq <= 2].index
fs = ["mcap", "pe", "pb", "roe_ann", "rev_g", "np_g", "gm", "dy", "vol26", "to13", "mom52"]
H = P[P.held == 1]
c = pd.DataFrame({"core(>=8q)": H[H.code.isin(core)][fs].median(), "churn(<=2q)": H[H.code.isin(churn)][fs].median(),
                  "market": P[P.held == 0][fs].median()}).round(3)
print("\n== core vs churn medians =="); print(c.to_string()); print(len(core), len(churn))
print("core industries:", H[H.code.isin(core)].drop_duplicates("code").ind.value_counts().head(15).to_dict())
print("churn industries:", H[H.code.isin(churn)].drop_duplicates("code").ind.value_counts().head(15).to_dict())
c.to_csv(f"{S}/t9_core_churn.csv")
# ROE stability: std of roe over quarters for core vs churn
sd = P.groupby("code").roe_ann.std()
print("roe std median core %.2f churn %.2f market %.2f" % (sd[core].median(), sd[churn].median(), sd[~sd.index.isin(nq.index)].median()))
# share of holdings with positive profit, dividend payer
print("profitable: held %.3f mkt %.3f" % ((H.eps_ann > 0).mean(), np.average(P[P.held==0].eps_ann.dropna() > 0, weights=P[P.held==0].dropna(subset=['eps_ann']).w)))
print("div payer: held %.3f mkt %.3f" % ((H.dy > 0).mean(), np.average(P[P.held==0].dy > 0, weights=P[P.held==0].w)))
# board
P["board"] = np.select([P.code.str[:3].isin(["688"]), P.code.str[:3].isin(["300", "301"])], ["科创板", "创业板"], "主板")
b = pd.DataFrame({"held": P[P.held == 1].board.value_counts(normalize=True),
                  "mkt": P[P.held == 0].groupby("board").w.sum() / P[P.held == 0].w.sum()}).round(3)
print(b.to_string())
