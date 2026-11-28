"""社保基金 组合级持仓明细 (前十大流通股东口径): 每行 = 某社保组合 × 某只股票."""
import re
import akshare as ak
import pandas as pd

_CN = dict(zip("零〇一二三四五六七八九", "00123456789"))


def _parse_pid(name: str):
    """'全国社保基金四一三组合' -> ('413', '4xx'); '博时基金-社保基金16011组合' -> ('16011', '基本养老')"""
    m = re.search(r"社保基金(划转)?([零〇一二三四五六七八九\d]+)组合", name)
    if not m:
        return None, None
    pid = "".join(_CN.get(c, c) for c in m.group(2))
    series = "划转" if m.group(1) else (f"{pid[0]}xx" if len(pid) == 3 else "基本养老")
    return pid, series


def get_ssf_holdings_detail(report_date: str, pid: str | None = None) -> pd.DataFrame | None:
    """report_date: 报告期 'YYYYMMDD' (季末, 如 '20260930'); pid: 可选, 只取某个组合 (如 '413')"""
    print(f"正在获取 {report_date} 报告期的社保基金组合持仓明细...")
    try:
        df = ak.stock_gdfx_free_holding_analyse_em(date=report_date)  # 全市场前十大流通股东, 较慢 (~1-2 分钟)
    except Exception as e:
        print(f"数据获取失败: {e}")
        return None
    df = df[df["股东名称"].str.contains("社保基金", na=False)].copy()
    df[["组合编号", "系列"]] = pd.DataFrame(df["股东名称"].map(_parse_pid).tolist(), index=df.index)
    df = df.rename(columns={"期末持股-数量": "持股数", "期末持股-数量变化": "持股变化",
                            "期末持股-数量变化比例": "变化比例", "期末持股-持股变动": "变动",
                            "期末持股-流通市值": "持仓市值"})
    df["持仓市值(亿)"] = (df["持仓市值"] / 1e8).round(3)
    cols = ["报告期", "公告日", "组合编号", "系列", "股东名称", "股票代码", "股票简称",
            "持股数", "持股变化", "变化比例", "变动", "持仓市值(亿)"]
    df = df[cols].sort_values(["组合编号", "持仓市值(亿)"], ascending=[True, False]).reset_index(drop=True)
    if pid is not None:
        df = df[df["组合编号"] == str(pid)].reset_index(drop=True)
    print(f"获取成功: {len(df)} 条, {df['组合编号'].nunique()} 个组合, {df['股票代码'].nunique()} 只股票")
    return df


if __name__ == "__main__":
    d = get_ssf_holdings_detail("20260930")
    print(d.head(10).to_string())
    print(d.groupby("组合编号")["持仓市值(亿)"].agg(["count", "sum"]).sort_values("sum", ascending=False).head(10))
