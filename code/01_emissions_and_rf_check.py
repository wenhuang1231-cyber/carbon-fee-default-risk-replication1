"""
只處理你下載的兩個檔案（不含任何模擬或預估資料）
  data/raw/moenv_ghg_2022_2024.csv → 2023 年（民國 112 年）高碳排名單（任一工廠 直接＋間接 ≥ 25,000 公噸 CO2e）
  data/processed/rf.csv            → 利率檔檢查（先執行 00_prepare_rf.py 產生）
輸出：data/processed/treat_list_env.csv、data/processed/env_firm_2023.csv、output/tables/env_by_industry.csv、
      output/tables/env_by_year.csv、output/tables/results.txt
執行方式：在資料包根目錄執行 python code/01_emissions_and_rf_check.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, TAB = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "output" / "tables"
PROC.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

TH = 25000
d = pd.read_csv(RAW / "moenv_ghg_2022_2024.csv", encoding="cp950", skiprows=1, dtype=str)
d.columns = ["year", "id", "name", "tax", "direct", "indirect", "total", "city", "industry"]
for c in ("direct", "indirect", "total"):
    d[c] = pd.to_numeric(d[c].str.replace(",", ""), errors="coerce")
d["tax"] = d["tax"].str.replace(r"^\s*ID\s*", "", regex=True).str.strip().str.zfill(8)
d["calc"] = d["direct"].fillna(0) + d["indirect"].fillna(0)
d["year_ad"] = d["year"].astype(int) + 1911

out = []
out.append("=== 一、環境部檔案檢查 ===")
out.append(f"總列數 {len(d)}；欄位缺漏：統編 {int(d['tax'].isna().sum())}、行業別 {int(d['industry'].isna().sum())}")
bad = ((d['calc'] - d['total']).abs() > 1).sum()
out.append(f"『直接＋間接』與合計欄不一致的列數：{int(bad)}")

by_year = d.groupby("year_ad").agg(工廠數=("id", "size"), 公司數=("tax", "nunique"),
                                   工廠達門檻=("calc", lambda s: int((s >= TH).sum())),
                                   排放合計_公噸=("calc", "sum")).reset_index()
firm = d.groupby(["year_ad", "tax"]).agg(max_factory=("calc", "max")).reset_index()
by_year["公司達門檻(任一廠)"] = by_year["year_ad"].map(firm.groupby("year_ad")["max_factory"].apply(lambda s: int((s >= TH).sum())))
by_year.to_csv(TAB / "env_by_year.csv", index=False, encoding="utf-8-sig")
out.append("\n=== 二、各年度（西元）===")
out.append(by_year.to_string(index=False))

x = d[d["year_ad"] == 2023]
f = x.groupby("tax").agg(first_factory_name=("name", "first"), factories=("id", "size"), max_factory=("calc", "max"),
                         emis_2023=("calc", "sum"), industry=("industry", lambda s: s.mode()[0] if s.notna().any() else "")).reset_index()
f["treat"] = (f["max_factory"] >= TH).astype(int)
tl = f[f["treat"] == 1].sort_values("emis_2023", ascending=False)
tl.to_csv(PROC / "treat_list_env.csv", index=False, encoding="utf-8-sig")
f.sort_values("emis_2023", ascending=False).to_csv(PROC / "env_firm_2023.csv", index=False, encoding="utf-8-sig")  # 全部 304 家，供 02 號程式使用
out.append("\n=== 三、2023 年（民國 112 年）處理組 ===")
out.append(f"公司 {len(f)} 家；任一工廠 ≥ {TH:,}：{len(tl)} 家；名單內所有工廠 < 門檻：{int((f['treat']==0).sum())} 家")
out.append(f"高碳組合計排放 {tl['emis_2023'].sum():,.0f} 公噸，占名單內總排放 {tl['emis_2023'].sum()/f['emis_2023'].sum():.1%}")
out.append("\n排放量前 15 名公司（以統編彙總；first_factory_name 為該統編第一筆工廠名稱，非公司全名）：")
out.append(tl.head(15)[["first_factory_name", "factories", "emis_2023"]].to_string(index=False))

byi = x.groupby("industry").agg(工廠數=("id", "size"), 公司數=("tax", "nunique"), 排放_公噸=("calc", "sum")).sort_values("排放_公噸", ascending=False)
byi.to_csv(TAB / "env_by_industry.csv", encoding="utf-8-sig")
out.append("\n=== 四、2023 年各行業（前 10，依排放量）===")
out.append(byi.head(10).to_string())

r = pd.read_csv(PROC / "rf.csv")
out.append("\n=== 五、利率檔（一年期存款牌告利率，%）===")
out.append(f"期間 {r['ym'].iloc[0]} ～ {r['ym'].iloc[-1]}，共 {len(r)} 個月；缺值 {int(r['rf'].isna().sum())}")
chg = r[r["rf"].diff().fillna(0) != 0]
out.append("調整月份：" + "、".join(f"{a}→{b:.2f}" for a, b in zip(chg["ym"], chg["rf"])))
out.append(f"樣本期 2022-10 ～ 2026-09 內：最小 {r[r.ym>='2022-10'].rf.min():.2f}，最大 {r[r.ym>='2022-10'].rf.max():.2f}；2026-10 無資料")
open(TAB / "results.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
