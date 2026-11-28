import pandas as pd, numpy as np, sys
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
d = pd.read_pickle(sys.argv[1])
dates = sorted(d)
h = pd.concat([v.assign(q=k) for k, v in d.items()], ignore_index=True)
h["mv"] = h["持股市值"] / 1e8
h.to_pickle(sys.argv[2])

# 1. per-quarter summary
rows = []
prev = None
for q in dates:
    cur = d[q].set_index("股票代码")
    s = dict(q=q, n=len(cur), mv=cur["持股市值"].sum() / 1e8,
             top10_share=cur["持股市值"].nlargest(10).sum() / cur["持股市值"].sum(),
             top50_share=cur["持股市值"].nlargest(50).sum() / cur["持股市值"].sum(),
             median_mv=cur["持股市值"].median() / 1e8)
    s.update(cur["持股变化"].value_counts().to_dict())
    if prev is not None:
        s["enter_vs_prev"] = len(set(cur.index) - set(prev.index))
        s["exit_vs_prev"] = len(set(prev.index) - set(cur.index))
        s["kept"] = len(set(cur.index) & set(prev.index))
    rows.append(s); prev = cur
print(pd.DataFrame(rows).round(3).to_string())

# 2. holding spells (consecutive quarters present)
idx = {q: i for i, q in enumerate(dates)}
h["qi"] = h["q"].map(idx)
pres = h.pivot_table(index="股票代码", columns="qi", values="mv", aggfunc="sum")
n_q = pres.notna().sum(1)
print("\n# quarters present distribution (of", len(pres), "stocks)")
print(n_q.value_counts().sort_index().to_string())
# spells, excluding left-censored (start at 0) and right-censored (end at last)
spells = []
for code, r in pres.notna().iterrows():
    arr = r.values.astype(int); i = 0
    while i < len(arr):
        if arr[i]:
            j = i
            while j + 1 < len(arr) and arr[j + 1]: j += 1
            spells.append((code, i, j, j - i + 1)); i = j + 1
        else:
            i += 1
sp = pd.DataFrame(spells, columns=["code", "s", "e", "len"])
full = sp[(sp.s > 0) & (sp.e < len(dates) - 1)]
print("\ncompleted spells (entered & exited within window):", len(full))
print(full["len"].describe().to_string())
print(full["len"].value_counts().sort_index().to_string())
print("left-censored(still since 23Q4) & right-censored all 12q:", (sp.len == len(dates)).sum())
# re-entry
print("stocks with >1 spell:", (sp.groupby("code").size() > 1).sum())

# 3. new-position behaviour: next quarter action after 新进
nxt = h.merge(h[["股票代码", "qi", "持股变化", "持股总数"]].assign(qi=lambda x: x.qi - 1),
              on=["股票代码", "qi"], how="left", suffixes=("", "_next"))
nxt["持股变化_next"] = nxt["持股变化_next"].fillna("退出(未披露)")
last = len(dates) - 1
print("\n# next-quarter action conditional on this-quarter action")
print(pd.crosstab(nxt[nxt.qi < last]["持股变化"], nxt[nxt.qi < last]["持股变化_next"], normalize="index").round(3).to_string())

# 4. holding count & fund families
print("\n# 持有基金家数 dist (last q)")
print(d[dates[-1]]["持有基金家数"].value_counts().sort_index().to_string())
print(h.groupby("q")["持有基金家数"].mean().round(2).to_string())

# 5. change ratio stats
print("\n# 持股变动比例 by action")
print(h.groupby("持股变化")["持股变动比例"].describe().round(1).to_string())

# 6. long-core: present all 12 quarters
core = pres[pres.notna().all(1)]
names = h.sort_values("qi").groupby("股票代码")["股票简称"].last()
core_df = pd.DataFrame({"name": names[core.index], "mv_23Q4": core[0], "mv_26Q3": core[last]}).sort_values("mv_26Q3", ascending=False)
print("\n# core holdings present all 12 quarters:", len(core_df))
print(core_df.head(40).round(1).to_string())
core_df.to_csv(sys.argv[3], encoding="utf-8-sig")
sp.to_csv(sys.argv[4], index=False)
