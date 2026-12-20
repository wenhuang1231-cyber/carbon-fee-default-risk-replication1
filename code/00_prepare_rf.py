"""
把中央銀行「五大銀行存放款平均利率」下載檔轉成 01 號程式使用的格式。
輸入：data/raw/cbc_5banks_deposit_rate.csv（欄位：期間、一年期存款牌告利率；期間格式如 2021M10）
輸出：data/processed/rf.csv（欄位：ym＝YYYY-MM、rf＝年利率，單位 %）
執行方式：在資料包根目錄執行 python code/00_prepare_rf.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "data" / "raw" / "cbc_5banks_deposit_rate.csv"
dst = ROOT / "data" / "processed" / "rf.csv"

r = pd.read_csv(src, encoding="utf-8-sig", dtype=str)
r.columns = ["period", "rf"]
r["ym"] = r["period"].str.replace("M", "-", regex=False)
r["rf"] = pd.to_numeric(r["rf"])
dst.parent.mkdir(parents=True, exist_ok=True)
r[["ym", "rf"]].to_csv(dst, index=False)
print(f"已輸出 {dst.relative_to(ROOT)}：{r['ym'].iloc[0]} ～ {r['ym'].iloc[-1]}，共 {len(r)} 個月")
