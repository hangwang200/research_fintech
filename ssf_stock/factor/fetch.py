import akshare as ak, pandas as pd, numpy as np, sys, os, time, warnings
warnings.filterwarnings("ignore")
S = sys.argv[1]
os.makedirs(f"{S}/data", exist_ok=True)

def cached(name, fn):
    p = f"{S}/data/{name}.pkl"
    if os.path.exists(p):
        return pd.read_pickle(p)
    for k in range(3):
        try:
            df = fn(); df.to_pickle(p); return df
        except Exception as e:
            print("ERR", name, e, flush=True); time.sleep(3)
    return None

what = sys.argv[2]
if what == "fund":
    qs = pd.date_range("2023-09-30", "2026-09-30", freq="QE").strftime("%Y%m%d")
    for q in qs:
        cached(f"yjbb_{q}", lambda q=q: ak.stock_yjbb_em(date=q)); print("yjbb", q, flush=True)
    for y in ["20231231", "20241231", "20250630", "20251231", "20260630"]:
        cached(f"fhps_{y}", lambda y=y: ak.stock_fhps_em(date=y)); print("fhps", y, flush=True)
    cached("spot", ak.stock_zh_a_spot_em); print("spot done", flush=True)
elif what == "px":
    codes = pd.read_csv(sys.argv[3], dtype=str)["code"].tolist()
    for i, c in enumerate(codes):
        cached(f"px_{c}", lambda c=c: ak.stock_zh_a_hist(symbol=c, period="weekly", start_date="20230101",
                                                        end_date="20261107", adjust="qfq")[["日期", "收盘", "成交额", "换手率"]])
        if i % 100 == 0: print("px", i, len(codes), flush=True)
    print("px done")
