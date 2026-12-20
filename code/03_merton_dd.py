"""
03 號程式：建立公司月資料，並以 Merton 模型計算違約距離（DD）。

本程式補完 notebook 第 15 格（該格寫到財報合併即中斷）。資料讀取、股權波動率與財報對齊的做法
沿用 notebook 第 15 格；Merton 求解、μ_A、DD 與控制變數依報告 2.2–2.4 節的規格撰寫。

輸入：
  data/raw/tej/company.csv、fin_quarterly.csv、mv_*.csv、return_*.csv   TEJ 資料（不附）
  data/processed/rf.csv                                                00 號程式產生
  data/manual/treat_list.csv                                           144 家處理組名單
輸出：
  data/processed/monthly_DD_panel.csv   公司月資料（含 TEJ 數值，已列入 .gitignore，不上傳）
  output/tables/merton_summary.csv      各年度 DD 彙總統計（可公開，用來和檢查報表核對）

執行方式：在資料包根目錄執行 python code/03_merton_dd.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr

# ---------- 設定（與 config.yaml、報告 2.3 節一致） ----------
SAMPLE_START, SAMPLE_END = "2022-10", "2026-10"
T = 1.0                       # 到期期間（年）
VOL_WINDOW, VOL_MIN = 252, 60   # 股權波動率：過去 252 個交易日，至少 60 筆（此設定重現檢查報表的有效筆數）
EXTREME_RET = 0.30            # |日報酬| > 30% 視為異常值，不納入波動率
MU_WINDOW, MU_MIN = 12, 6     # μ_A：滯後 12 個月資產對數報酬平均，至少 6 個月
RATE_MODE = "fixed"           # "fixed"：固定 FIXED_RATE；"monthly"：逐月採用 rf.csv
FIXED_RATE = 0.017
POLICY = {"post_announcement": "2024-10", "post_effective": "2025-01", "post_payment": "2026-05"}
# -------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
TEJ = ROOT / "data" / "raw" / "tej"
PROC, TAB = ROOT / "data" / "processed", ROOT / "output" / "tables"


def need(pattern, n_expected=None):
    files = sorted(TEJ.glob(pattern))
    if not files:
        sys.exit(f"找不到 data/raw/tej/{pattern}。請依 data/raw/TEJ_放置說明.md 放入 TEJ 資料。")
    if n_expected and len(files) != n_expected:
        print(f"⚠ {pattern} 找到 {len(files)} 個檔案（預期 {n_expected} 個）：缺少的期間將沒有 DD。")
    return files


def read8(p, usecols=None):
    return pd.read_csv(p, encoding="utf-8-sig", low_memory=False, usecols=usecols, dtype={"代號": str})


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def code_norm(s):
    x = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return x.where(~x.str.fullmatch(r"\d+"), x.str.zfill(4))


# ---------- 1. 公司基本資料與處理組 ----------
company = read8(need("company*.csv")[0])
company["code"] = code_norm(company["代號"])
company = company.drop_duplicates("code")
for c in ("TSE上市日", "OTC上市日", "下市日期"):
    company[c] = pd.to_datetime(company[c], errors="coerce")
company["listing_date"] = company["TSE上市日"].fillna(company["OTC上市日"])

treat0 = pd.read_csv(ROOT / "data" / "manual" / "treat_list.csv", encoding="cp950", header=3, dtype=str)
treat0.columns = treat0.columns.str.strip()
treat_codes = set(code_norm(treat0.loc[treat0["treat"].str.strip() == "1", "code (股票代號)"]))
print("處理組名單家數：", len(treat_codes))

# ---------- 2. 日資料 → 股權波動率 → 月底資料 ----------
mv = pd.concat([read8(f, ["代號", "年月日", "市值(百萬元)"]) for f in need("mv_*.csv", 5)], ignore_index=True)
ret = pd.concat([read8(f, ["代號", "年月日", "日報酬率 %"]) for f in need("return_*.csv", 5)], ignore_index=True)
for d in (mv, ret):
    d["code"] = code_norm(d["代號"])
    d["date"] = pd.to_datetime(d["年月日"], errors="coerce")
mv["E_mn"] = to_num(mv["市值(百萬元)"])
ret["ret"] = to_num(ret["日報酬率 %"]) / 100
daily = (mv[["code", "date", "E_mn"]].dropna()
         .merge(ret[["code", "date", "ret"]], on=["code", "date"], how="left")
         .drop_duplicates(["code", "date"]).sort_values(["code", "date"]).reset_index(drop=True))
del mv, ret
daily["extreme"] = daily["ret"].abs() > EXTREME_RET
daily["ret_clean"] = daily["ret"].where(~daily["extreme"])
g = daily.groupby("code", sort=False)
daily["sigmaE_raw"] = g["ret"].transform(lambda s: s.rolling(VOL_WINDOW, min_periods=VOL_MIN).std()) * np.sqrt(252)
daily["sigmaE"] = g["ret_clean"].transform(lambda s: s.rolling(VOL_WINDOW, min_periods=VOL_MIN).std()) * np.sqrt(252)
daily["n_ret_252"] = g["ret_clean"].transform(lambda s: s.rolling(VOL_WINDOW, min_periods=1).count())
daily["n_extreme_252"] = g["extreme"].transform(lambda s: s.rolling(VOL_WINDOW, min_periods=1).sum())
daily["ym"] = daily["date"].dt.to_period("M")
panel = daily.groupby(["code", "ym"], sort=False).tail(1).copy()   # 每月最後一個交易日
del daily
panel = panel[(panel["ym"] >= pd.Period(SAMPLE_START)) & (panel["ym"] <= pd.Period(SAMPLE_END))]
panel["date"] = panel["ym"].dt.to_timestamp("M")

# 研究樣本：市值資料中所有非金融業公司（含研究期間內下市櫃者）
panel = panel.merge(company[["code", "名稱", "上市別", "TSE產業_名稱", "TEJ產業_名稱", "listing_date", "下市日期"]],
                    on="code", how="left")
panel = panel[panel["TSE產業_名稱"].fillna("") != "金融業"].copy()
panel["Treat"] = panel["code"].isin(treat_codes).astype(int)
print(f"公司月資料：{len(panel):,} 筆，{panel['code'].nunique():,} 家")

# ---------- 3. 季財報：依財報發布日對齊（只用當月底以前已公布的財報） ----------
fin = read8(need("fin_quarterly*.csv")[0])
fin.columns = fin.columns.str.strip()
fin["code"] = code_norm(fin["代號"])
fin["publish_date"] = pd.to_datetime(fin["財報發布日"], errors="coerce")
fin["report_period"] = pd.to_datetime(fin["年/月"].astype(str) + "/01", errors="coerce")
cols = {"流動負債": "current_liab_mn", "非流動負債": "noncurrent_liab_mn", "負債總額": "total_liab_mn",
        "資產總額": "assets_mn", "股東權益總額": "equity_mn", "現金及約當現金": "cash_mn",
        "營業收入淨額": "revenue_mn", "歸屬母公司淨利（損）": "net_income_mn"}
for k, v in cols.items():
    fin[v] = to_num(fin[k]) / 1000          # TEJ 財報單位為千元，換算為百萬元
fin = (fin.dropna(subset=["code", "publish_date", "report_period"])
       .sort_values(["code", "report_period"]).drop_duplicates(["code", "publish_date"], keep="last"))
fin["sales_growth_yoy"] = fin.groupby("code")["revenue_mn"].pct_change(4, fill_method=None)
fin["D_mn"] = fin["current_liab_mn"] + 0.5 * fin["noncurrent_liab_mn"]
keep = ["code", "publish_date", "report_period", "D_mn", *cols.values(), "sales_growth_yoy"]
panel = pd.merge_asof(panel.sort_values("date"), fin[keep].sort_values("publish_date"),
                      left_on="date", right_on="publish_date", by="code", direction="backward")

# ---------- 4. 無風險利率 ----------
if RATE_MODE == "fixed":
    panel["r_proxy"] = FIXED_RATE
else:
    rf = pd.read_csv(PROC / "rf.csv")
    rf["ym"] = pd.PeriodIndex(rf["ym"], freq="M")
    rf = rf.set_index("ym")["rf"].reindex(pd.period_range(SAMPLE_START, SAMPLE_END, freq="M")).ffill() / 100
    panel["r_proxy"] = panel["ym"].map(rf)

# ---------- 5. Merton 求解：由 E、σE 反推 V、σV ----------
E, D, sE, r = (panel[c].to_numpy(float) for c in ("E_mn", "D_mn", "sigmaE", "r_proxy"))
ok = (E > 0) & (D > 0) & (sE > 0) & np.isfinite(E + D + sE + r)
V = np.where(ok, E + D * np.exp(-r * T), np.nan)
sV = np.where(ok, sE * E / V, np.nan)
converged = np.zeros(len(E), bool)
for _ in range(200):
    d1 = (np.log(V / D) + (r + 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
    d2 = d1 - sV * np.sqrt(T)
    Nd1 = ndtr(d1)
    V_new = V - (V * Nd1 - D * np.exp(-r * T) * ndtr(d2) - E) / np.maximum(Nd1, 1e-12)   # Newton 步
    V_new = np.maximum(V_new, E)                                                          # 資產價值不低於股權
    sV_new = sE * E / (V_new * np.maximum(ndtr((np.log(V_new / D) + (r + 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))), 1e-12))
    step = np.nanmax(np.abs(np.r_[(V_new - V) / V, sV_new - sV][np.r_[ok, ok]])) if ok.any() else 0
    V, sV = V_new, sV_new
    if step < 1e-10:
        break
d1 = (np.log(V / D) + (r + 0.5 * sV ** 2) * T) / (sV * np.sqrt(T))
resid = V * ndtr(d1) - D * np.exp(-r * T) * ndtr(d1 - sV * np.sqrt(T)) - E
converged = ok & (np.abs(resid) <= 1e-6 * np.maximum(E, 1))
panel["asset_value_mn"] = np.where(converged, V, np.nan)
panel["asset_volatility"] = np.where(converged, sV, np.nan)
panel["merton_converged"] = converged

# ---------- 6. μ_A 與 DD ----------
panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
panel["asset_logret"] = panel.groupby("code")["asset_value_mn"].transform(lambda s: np.log(s).diff())
panel["mu_A"] = panel.groupby("code")["asset_logret"].transform(
    lambda s: s.shift(1).rolling(MU_WINDOW, min_periods=MU_MIN).mean()) * 12
lnVD = np.log(panel["asset_value_mn"] / panel["D_mn"])
sVt = panel["asset_volatility"] * np.sqrt(T)
panel["DD_main"] = (lnVD + (panel["mu_A"] - 0.5 * panel["asset_volatility"] ** 2) * T) / sVt
panel["DD_mu_rf"] = (lnVD + (panel["r_proxy"] - 0.5 * panel["asset_volatility"] ** 2) * T) / sVt
panel["PD_main"] = ndtr(-panel["DD_main"])
panel["PD_mu_rf"] = ndtr(-panel["DD_mu_rf"])

# ---------- 7. 控制變數（落後一期）與政策變數 ----------
panel["ln_assets"] = np.log(panel["assets_mn"].where(panel["assets_mn"] > 0))
panel["leverage"] = panel["total_liab_mn"] / panel["assets_mn"]
panel["roa_q"] = panel["net_income_mn"] / panel["assets_mn"]
panel["market_to_book"] = panel["E_mn"] / panel["equity_mn"].where(panel["equity_mn"] > 0)
panel["cash_ratio"] = panel["cash_mn"] / panel["assets_mn"]
panel["company_age"] = (panel["date"] - panel["listing_date"]).dt.days / 365.25
controls = ["ln_assets", "leverage", "roa_q", "market_to_book", "cash_ratio", "sales_growth_yoy", "company_age"]
for c in controls:
    panel[c + "_lag1"] = panel.groupby("code")[c].shift(1)
for name, ym in POLICY.items():
    panel[name] = (panel["ym"] >= pd.Period(ym)).astype(int)
panel["policy_phase"] = np.select(
    [panel["post_payment"] == 1, panel["post_effective"] == 1, panel["post_announcement"] == 1],
    ["首次繳費後", "正式實施至首次繳費", "公告至正式實施"], "政策公告前")
panel["industry_month"] = panel["TSE產業_名稱"].fillna("NA") + "_" + panel["ym"].astype(str)
panel["ym"] = panel["ym"].astype(str)

out_cols = ["code", "名稱", "ym", "date", "上市別", "TSE產業_名稱", "TEJ產業_名稱", "Treat", "policy_phase",
            "E_mn", "sigmaE_raw", "sigmaE", "n_ret_252", "n_extreme_252", "publish_date", "report_period",
            "D_mn", "current_liab_mn", "noncurrent_liab_mn", "total_liab_mn", "r_proxy",
            "asset_value_mn", "asset_volatility", "merton_converged", "mu_A",
            "DD_main", "PD_main", "DD_mu_rf", "PD_mu_rf",
            *[c + "_lag1" for c in controls], *POLICY, "industry_month"]
PROC.mkdir(parents=True, exist_ok=True)
panel[out_cols].to_csv(PROC / "monthly_DD_panel.csv", index=False, encoding="utf-8-sig")

# ---------- 8. 彙總統計（可公開） ----------
panel["year"] = panel["ym"].str[:4].astype(int)
rows = []
for (yr, grp), d in [((y, "全樣本"), d) for y, d in panel.groupby("year")] + \
                    [((y, "處理組" if t else "控制組"), d) for (y, t), d in panel.groupby(["year", "Treat"])]:
    row = {"year": yr, "group": grp, "obs": len(d)}
    for v in ("DD_main", "DD_mu_rf"):
        s = d[v].dropna()
        row |= {f"{v}_count": len(s), f"{v}_mean": s.mean(), f"{v}_median": s.median(), f"{v}_std": s.std()}
    rows.append(row)
summ = pd.DataFrame(rows).sort_values(["year", "group"])
TAB.mkdir(parents=True, exist_ok=True)
summ.to_csv(TAB / "merton_summary.csv", index=False, encoding="utf-8-sig")
print(f"Merton 收斂：{int(converged.sum()):,} / {int(ok.sum()):,} 筆可估計")
print(f"DD_main 有效：{panel['DD_main'].notna().sum():,} 筆，中位數 {panel['DD_main'].median():.2f}")
print(summ.round(4).to_string(index=False))
