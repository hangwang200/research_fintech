"""下载全市场前十大流通股东明细 (含社保各组合名称、公告日). 用法: python fetch_gdfx.py <DIR>"""
import akshare as ak, pandas as pd, sys, os, time
S = sys.argv[1]
for q in pd.date_range("2023-12-31", "2026-09-30", freq="QE").strftime("%Y%m%d"):
    p = f"{S}/data/gdfx_{q}.pkl"
    if os.path.exists(p): continue
    for k in range(3):
        try:
            ak.stock_gdfx_free_holding_analyse_em(date=q).to_pickle(p); print("ok", q, flush=True); break
        except Exception as e:
            print("ERR", q, e, flush=True); time.sleep(5)
print("gdfx done")
