"""
02 號程式：把環境部排放名單比對到上市櫃公司，產生處理組與控制組。

輸入：
  data/processed/env_firm_2023.csv   01 號程式產生（2023 年 304 家，以統編彙總，含 treat 欄）
  data/raw/tej/company.csv           TEJ 公司基本資料（不附，見 data/raw/TEJ_放置說明.md）
  data/manual/parent_map.csv         子公司統編 → 上市櫃母公司代號的人工對照表（作者填寫）
輸出：
  data/processed/treatment_list.csv  處理組（上市櫃母公司層級）
  data/processed/sample_firms.csv    研究樣本：每家公司的組別（treat / control）
  output/tables/match_report.txt     比對漏斗與尚未對應的高碳排公司
  data/manual/parent_map.csv         檔案不存在時，自動產生待填範本

執行方式：在資料包根目錄執行 python code/02_match_listed.py

比對規則（對應報告 2.1 節）：
  1. 環境部統編先查 parent_map；有填母公司代號者，歸到該母公司。
  2. 其餘以統編直接對到 TEJ「統一編號」。
  3. 只保留研究期間內曾在上市櫃交易的普通股（代號為 4 位數字），排除金融業與存託憑證；
     研究期間內下市櫃的公司保留。
  4. 處理組：母公司底下任一家「電力業或製造業」成員公司，其任一工廠排放 ≥ 25,000 公噸 CO2e。
  5. 控制組：由 CONTROL_MODE 決定（見下方設定）。曾有任一工廠達門檻、但不屬電力業或製造業的公司，
     兩組都排除。
"""
from pathlib import Path
import sys
import pandas as pd

# ---------- 設定（與 config.yaml 一致） ----------
SAMPLE_START = "2022/10/01"
SAMPLE_END = "2026/10/31"
EXCLUDE_TSE_INDUSTRY = {"金融業", "存託憑證"}
# 控制組定義：
#   "all_other"      ：研究樣本中所有非處理組公司
#   "same_industry"  ：只保留與處理組同 TSE 產業的非處理組公司（報告 2.1 節的文字定義）
CONTROL_MODE = "all_other"


# 環境部行業分類中，不屬於製造業（行業標準分類 C）或電力及燃氣供應業（D）的類別。
# 注意：染整業、紡紗業、織布業、不織布業、金屬加工處理業、肉類加工及保藏業等名稱裡沒有「製造業」，
# 但都屬於 C 大類，所以不能用「名稱含製造業」來判斷。
NOT_IN_SCOPE_INDUSTRY = {"綜合研究發展服務業", "機械器具批發業"}
# 蒸汽供應業、氣體燃料供應業屬 D 大類（電力及燃氣供應業）。報告寫「電力業」，若只要電力供應業，改成 False。
INCLUDE_STEAM_GAS = True


def is_power_or_manufacturing(env_industry: str) -> bool:
    """環境部行業分類是否屬電力業或製造業。"""
    s = str(env_industry)
    if s in NOT_IN_SCOPE_INDUSTRY or s in ("", "nan"):
        return False
    if s in ("蒸汽供應業", "氣體燃料供應業"):
        return INCLUDE_STEAM_GAS
    return True
# -------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
PROC, TAB, MANUAL = ROOT / "data" / "processed", ROOT / "output" / "tables", ROOT / "data" / "manual"
TEJ_COMPANY = ROOT / "data" / "raw" / "tej" / "company.csv"
PARENT_MAP = MANUAL / "parent_map.csv"


def clean_tax(s):
    return s.astype(str).str.replace(r"^\s*ID\s*", "", regex=True).str.strip().str.zfill(8)


if not TEJ_COMPANY.exists():
    sys.exit(f"找不到 {TEJ_COMPANY.relative_to(ROOT)}。請依 data/raw/TEJ_放置說明.md 放入 TEJ 公司基本資料。")

# ---- 讀檔 ----
env = pd.read_csv(PROC / "env_firm_2023.csv", dtype={"tax": str})
env["tax"] = env["tax"].str.zfill(8)
env["ind_ok"] = env["industry"].map(is_power_or_manufacturing)

tej = pd.read_csv(TEJ_COMPANY, encoding="utf-8-sig", dtype=str)
tej["tax"] = clean_tax(tej["統一編號"])
for c in ("TSE上市日", "OTC上市日", "下市日期"):
    tej[c] = tej[c].fillna("")
first_listed = tej[["TSE上市日", "OTC上市日"]].replace("", "9999/99/99").min(axis=1)
tej["in_sample"] = (
    tej["代號"].str.match(r"^[1-9]\d{3}$")                         # 普通股（排除 ETF、存託憑證、特別股）
    & ~tej["TSE產業_名稱"].isin(EXCLUDE_TSE_INDUSTRY)
    & (first_listed <= SAMPLE_END)                                   # 研究期間結束前已上市櫃
    & ((tej["下市日期"] == "") | (tej["下市日期"] >= SAMPLE_START))  # 研究期間開始後才下市者保留
)
tax_to_code = tej.drop_duplicates("tax").set_index("tax")["代號"]

# ---- 母子公司對照表 ----
if PARENT_MAP.exists():
    pm = pd.read_csv(PARENT_MAP, dtype=str, encoding="utf-8-sig").fillna("")
    pm["sub_tax"] = pm["sub_tax"].str.zfill(8)
else:
    pm = pd.DataFrame(columns=["sub_tax", "sub_name", "emis_2023", "parent_code", "parent_name", "note", "source"])
pm_filled = pm[pm["parent_code"].str.strip() != ""].set_index("sub_tax")["parent_code"].str.strip()

# ---- 統編 → 上市櫃代號 ----
env["direct_code"] = env["tax"].map(tax_to_code)
env["code"] = env["tax"].map(pm_filled).where(lambda s: s.notna(), env["direct_code"])
env.loc[env["code"] == "NONE", "code"] = pd.NA          # parent_map 填 NONE：確認沒有上市櫃母公司
env["match_type"] = "unmatched"
env.loc[env["direct_code"].notna(), "match_type"] = "direct"
env.loc[env["tax"].isin(pm_filled.index), "match_type"] = "parent_map"
in_sample_codes = set(tej.loc[tej["in_sample"], "代號"])
env["code_in_sample"] = env["code"].isin(in_sample_codes)

# ---- 彙總到上市櫃公司 ----
m = env[env["code_in_sample"]].copy()
m["high_in_scope"] = (m["treat"] == 1) & m["ind_ok"]
m["high_out_scope"] = (m["treat"] == 1) & ~m["ind_ok"]
firm = m.groupby("code").agg(
    high_in_scope=("high_in_scope", "any"), high_out_scope=("high_out_scope", "any"),
    emis_2023=("emis_2023", "sum"), max_factory=("max_factory", "max"),
    env_members=("tax", lambda s: ";".join(s)), n_env_members=("tax", "size"),
).reset_index()

info = tej.loc[tej["in_sample"], ["代號", "名稱", "上市別", "TSE產業_名稱", "下市日期"]].rename(
    columns={"代號": "code", "名稱": "name", "上市別": "listing", "TSE產業_名稱": "tse_industry", "下市日期": "delist_date"})
sample = info.merge(firm, on="code", how="left")
sample[["high_in_scope", "high_out_scope"]] = sample[["high_in_scope", "high_out_scope"]].fillna(False).astype(bool)

treat_codes = set(sample.loc[sample["high_in_scope"], "code"])
excluded = sample["high_out_scope"] & ~sample["high_in_scope"]
sample["group"] = "control"
sample.loc[sample["code"].isin(treat_codes), "group"] = "treat"
sample.loc[excluded, "group"] = "excluded_out_of_scope"
treat_industries = set(sample.loc[sample["group"] == "treat", "tse_industry"])
same_ind_control = (sample["group"] == "control") & sample["tse_industry"].isin(treat_industries)
if CONTROL_MODE == "same_industry":
    sample.loc[(sample["group"] == "control") & ~same_ind_control, "group"] = "excluded_other_industry"
elif CONTROL_MODE != "all_other":
    sys.exit(f"CONTROL_MODE 設定錯誤：{CONTROL_MODE}")

# ---- 輸出 ----
treat = sample[sample["group"] == "treat"].sort_values("emis_2023", ascending=False)
treat[["code", "name", "listing", "tse_industry", "emis_2023", "max_factory", "n_env_members", "env_members"]].to_csv(
    PROC / "treatment_list.csv", index=False, encoding="utf-8-sig")
sample[sample["group"].isin(["treat", "control"])][["code", "name", "listing", "tse_industry", "delist_date", "group"]].to_csv(
    PROC / "sample_firms.csv", index=False, encoding="utf-8-sig")

# 尚未對應、且屬於處理組範圍的高碳排公司 → 寫進 parent_map 範本供作者填寫
confirmed_none = set(pm.loc[pm["parent_code"].str.strip() == "NONE", "sub_tax"])
unlisted = env[(env["treat"] == 1) & env["ind_ok"] & ~env["code_in_sample"]]
todo = unlisted[~unlisted["tax"].isin(confirmed_none)].sort_values("emis_2023", ascending=False)
MANUAL.mkdir(parents=True, exist_ok=True)
new_rows = todo[~todo["tax"].isin(pm["sub_tax"])]
if len(new_rows):
    add = pd.DataFrame({"sub_tax": new_rows["tax"], "sub_name": new_rows["first_factory_name"],
                        "emis_2023": new_rows["emis_2023"].round(0).astype("int64").astype(str),
                        "parent_code": "", "parent_name": "", "note": "", "source": ""})
    pd.concat([pm, add], ignore_index=True).to_csv(PARENT_MAP, index=False, encoding="utf-8-sig")

n_env_high = int((env["treat"] == 1).sum())
n_env_high_scope = int(((env["treat"] == 1) & env["ind_ok"]).sum())
hs = env[(env["treat"] == 1) & env["ind_ok"]]
n_ctrl_all = int(((sample["group"] == "control") | (sample["group"] == "excluded_other_industry")).sum())
rep = [
    "=== 02 號程式：比對上市櫃結果 ===",
    f"控制組定義（CONTROL_MODE）：{CONTROL_MODE}",
    "",
    "[處理組漏斗]",
    f"  環境部 2023 年任一工廠 ≥ 25,000 公噸：{n_env_high} 家（統編）",
    f"  其中屬電力業或製造業：{n_env_high_scope} 家",
    f"    以統編直接對到研究樣本：{int((hs['match_type'].eq('direct') & hs['code_in_sample']).sum())} 家",
    f"    經 parent_map 歸到母公司：{int((hs['match_type'].eq('parent_map') & hs['code_in_sample']).sum())} 家",
    f"    確認無上市櫃母公司（parent_map 填 NONE）：{int(unlisted['tax'].isin(confirmed_none).sum())} 家",
    f"    尚未對應、待填 parent_map：{len(todo)} 家",
    f"  彙總到上市櫃母公司後的處理組：{len(treat)} 家（報告為 144 家）",
    "",
    "[研究樣本]",
    f"  研究期間內上市櫃非金融普通股：{len(sample)} 家",
    f"  處理組：{len(treat)} 家",
    f"  控制組（all_other）：{n_ctrl_all} 家",
    f"  控制組（same_industry）：{int(same_ind_control.sum())} 家",
    f"  排除（達門檻但非電力業或製造業）：{int(excluded.sum())} 家",
    "  （報告與檢查報表：控制組 1,835 家、全樣本 1,979 家）",
    "",
    "[待填 parent_map 的高碳排公司，依排放量排序，前 30 家]",
    todo.head(30)[["tax", "first_factory_name", "emis_2023", "industry"]].to_string(index=False) if len(todo) else "  無",
]
TAB.mkdir(parents=True, exist_ok=True)
(TAB / "match_report.txt").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
