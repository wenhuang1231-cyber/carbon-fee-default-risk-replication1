"""
04 號程式：DID、事件研究與穩健性檢驗，產生報告表 1、表 2。

輸入：data/processed/monthly_DD_panel.csv（03 號程式產生）
輸出：
  output/tables/table1_main_results.csv    表 1：初步實證結果摘要
  output/tables/table2_robustness.csv      表 2：平行趨勢與其他檢驗
  output/tables/event_study_coefs.csv      事件研究各期係數
  output/tables/did_results.txt            完整迴歸結果，以及與報告數值的對照

執行方式：在資料包根目錄執行 python code/04_did_tables.py

模型（報告 2.4 節）：
  DD_it = β(Treat_i × Post_t) + γ'X_i,t−1 + α_i + λ_jt + ε_it
  α_i 公司固定效果、λ_jt 產業×月份固定效果；標準誤以公司層級群聚。
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

# ---------- 設定 ----------
POST_START = "2024-10"        # 費率拍板
EVENT_BASE = -1               # 事件研究基準期：2024 年 9 月（相對月份 −1）
LEADS = range(-12, -1)        # 聯合檢定的政策前領先期：−12 至 −2（共 11 期）
# 早於 −12 期的月份：「bin」併入 −12 期；「trim」從事件研究樣本刪除。報告未說明，預設 bin。
EVENT_PRE_MODE = "bin"
PLACEBO_POST = "2023-10"      # Placebo：虛構政策時點，只用真實政策前的樣本
CONTROLS = ["ln_assets_lag1", "leverage_lag1", "roa_q_lag1", "market_to_book_lag1",
            "cash_ratio_lag1", "sales_growth_yoy_lag1", "company_age_lag1"]
# 報告數值，用來在 did_results.txt 中對照
REPORT = {"主模型 DID": (0.031, 0.896), "替代 DD 模型（μ = r）": (-0.168, 0.411),
          "高負債異質性分析": (0.683, 0.015), "Placebo 安慰劑檢定（2023/10）": (-0.281, 0.287)}
REPORT_PRETREND = (29.414, 11, 0.00196)
# --------------------------

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "monthly_DD_panel.csv"
TAB = ROOT / "output" / "tables"
if not PANEL.exists():
    sys.exit("找不到 data/processed/monthly_DD_panel.csv，請先執行 03 號程式。")

df = pd.read_csv(PANEL, dtype={"code": str}, encoding="utf-8-sig")
df["ym_p"] = pd.PeriodIndex(df["ym"], freq="M")
df["post"] = (df["ym_p"] >= pd.Period(POST_START)).astype(int)
df["did"] = df["Treat"] * df["post"]
df["rel"] = (df["ym_p"] - pd.Period(POST_START)).apply(lambda x: x.n)


def sample(dep, extra=()):
    s = df.dropna(subset=[dep, *CONTROLS, "TSE產業_名稱", *extra]).copy()
    return s.replace([np.inf, -np.inf], np.nan).dropna(subset=[dep, *CONTROLS])


def fit(d, dep, regressors):
    """高維固定效果 OLS：公司＋產業×月份固定效果，公司層級群聚標準誤。
    註：公司年齡 = 月份 − 上市日，與公司固定效果＋產業×月份固定效果完全共線，會被自動剔除。"""
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=[dep, *regressors, *CONTROLS])
    rhs = " + ".join(regressors + CONTROLS)
    return pf.feols(f"{dep} ~ {rhs} | code + industry_month", data=d, vcov={"CRV1": "code"})


def coef(res, var):
    t = res.tidy()
    return float(t.loc[var, "Estimate"]), float(t.loc[var, "Pr(>|t|)"]), float(t.loc[var, "Std. Error"])


lines, t1, t2 = [], [], []


def record(label, res, var, d, purpose=""):
    b, p, _ = coef(res, var)
    t1.append({"指標": label, "β": round(b, 3), "p": round(p, 3), "結果解讀": "達統計顯著" if p < 0.05 else "未達統計顯著"})
    if purpose:
        t2.append({"檢驗項目": label, "檢驗目的": purpose, "估計結果": f"β = {b:.3f}", "p 值": round(p, 3),
                   "檢驗結果": "達統計顯著" if p < 0.05 else "未達統計顯著"})
    rb, rp = REPORT.get(label, (None, None))
    cmp = f"｜報告：β={rb}、p={rp}" if rb is not None else ""
    lines.append(f"{label}：β={b:.4f}，p={p:.4f}，N={res._N:,}，公司數={d['code'].nunique():,}{cmp}")
    lines.append(res.tidy().round(4).to_string())
    lines.append("")


# 1. 主模型 DID
d_main = sample("DD_main")
lines.append(f"DID 迴歸樣本：{len(d_main):,} 筆公司月觀測值，{d_main['code'].nunique():,} 家公司（報告：77,011 筆、1,942 家）\n")
record("主模型 DID", fit(d_main, "DD_main", ["did"]), "did", d_main)

# 2. 替代 DD 模型（μ = r）
d_alt = sample("DD_mu_rf")
record("替代 DD 模型（μ = r）", fit(d_alt, "DD_mu_rf", ["did"]), "did", d_alt, "檢查資產漂移率設定對結果的影響")

# 3. 事件研究與政策前聯合檢定
ev = d_main.copy()
if EVENT_PRE_MODE == "trim":
    ev = ev[ev["rel"] >= min(LEADS)]
ev["rel_b"] = ev["rel"].clip(lower=min(LEADS))
ks = sorted(k for k in ev["rel_b"].unique() if k != EVENT_BASE)
names = []
for k in ks:
    n = f"ev_m{-k}" if k < 0 else f"ev_p{k}"
    ev[n] = ((ev["rel_b"] == k) & (ev["Treat"] == 1)).astype(int)
    names.append(n)
res_ev = fit(ev, "DD_main", names)
tidy = res_ev.tidy()
lead_names = [n for n in (f"ev_m{-k}" for k in LEADS) if n in tidy.index]
if len(lead_names) < len(LEADS):
    print(f"⚠ 有 {len(LEADS) - len(lead_names)} 個領先期係數因共線被剔除")
coef_names = list(res_ev._coefnames)
idx = [coef_names.index(n) for n in lead_names]
b = tidy.loc[lead_names, "Estimate"].to_numpy()
V = np.asarray(res_ev._vcov)[np.ix_(idx, idx)]
chi2 = float(b @ np.linalg.solve(V, b))     # 以群聚共變異數計算的 Wald χ² 檢定
p_chi2 = float(stats.chi2.sf(chi2, len(lead_names)))
kept = [n for n in names if n in tidy.index]
coefs = pd.DataFrame({"相對月份": [ks[names.index(n)] for n in kept], "β": tidy.loc[kept, "Estimate"].to_numpy(),
                      "標準誤": tidy.loc[kept, "Std. Error"].to_numpy(), "p": tidy.loc[kept, "Pr(>|t|)"].to_numpy()})
t1.append({"指標": "政策前聯合檢定", "β": f"χ² = {chi2:.3f}；df = {len(lead_names)}", "p": round(p_chi2, 5),
           "結果解讀": "未通過平行趨勢檢定" if p_chi2 < 0.05 else "通過平行趨勢檢定"})
t2.insert(0, {"檢驗項目": "平行趨勢檢定", "檢驗目的": "檢查政策前處理組與控制組趨勢是否一致",
              "估計結果": f"χ² = {chi2:.3f}（df = {len(lead_names)}）", "p 值": round(p_chi2, 5),
              "檢驗結果": "未通過" if p_chi2 < 0.05 else "通過"})
lines.append(f"政策前聯合檢定（{min(LEADS)} 至 {max(LEADS)} 月，基準期 {EVENT_BASE}，早期月份處理方式：{EVENT_PRE_MODE}）："
             f"χ²={chi2:.3f}，df={len(lead_names)}，p={p_chi2:.5f}｜報告：χ²={REPORT_PRETREND[0]}、df={REPORT_PRETREND[1]}、p={REPORT_PRETREND[2]}\n")

# 4. 高負債異質性分析（以全樣本滯後負債比中位數分組）
#    完整三重差分需包含 Post × High：否則 Treat × Post × High 會一併吸收所有高負債公司（含控制組）
#    在政策後的共同變化。報告的數值與「不含 Post × High」的設定相符，此處兩者都估計並列出。
med = df["leverage_lag1"].median()
h = d_main.copy()
h["high"] = (h["leverage_lag1"] > med).astype(int)
h["did_high"], h["treat_high"], h["post_high"] = h["did"] * h["high"], h["Treat"] * h["high"], h["post"] * h["high"]
lines.append(f"高負債分組門檻（滯後負債比中位數）：{med:.4f}（報告：0.4159）")
record("高負債異質性分析", fit(h, "DD_main", ["did", "did_high", "high", "treat_high", "post_high"]), "did_high", h,
       "檢查高負債企業是否有較大的風險變化")
b_np, p_np, _ = coef(fit(h, "DD_main", ["did", "did_high", "high", "treat_high"]), "did_high")
lines.append(f"（對照）高負債異質性，不含 Post × High：β={b_np:.4f}，p={p_np:.4f}｜報告：β=0.683、p=0.015\n"
             "  報告數值與此設定相符；但缺少 Post × High 時，交乘項會混入高負債公司整體在政策後的變化。\n")

# 5. Placebo：虛構政策時點，只用真實政策前的樣本
pl = d_main[d_main["post"] == 0].copy()
pl["did_placebo"] = pl["Treat"] * (pl["ym_p"] >= pd.Period(PLACEBO_POST)).astype(int)
record("Placebo 安慰劑檢定（2023/10）", fit(pl, "DD_main", ["did_placebo"]), "did_placebo", pl,
       "檢查虛構政策時點是否產生效果")

# 主模型與替代模型列在表 1 前段，與報告順序一致
order = ["主模型 DID", "替代 DD 模型（μ = r）", "政策前聯合檢定", "高負債異質性分析", "Placebo 安慰劑檢定（2023/10）"]
table1 = pd.DataFrame(t1).set_index("指標").loc[order].reset_index()
table2 = pd.DataFrame(t2)
table2 = table2.set_index("檢驗項目").loc[["平行趨勢檢定", "高負債異質性分析", "Placebo 安慰劑檢定（2023/10）",
                                        "替代 DD 模型（μ = r）"]].reset_index()
TAB.mkdir(parents=True, exist_ok=True)
table1.to_csv(TAB / "table1_main_results.csv", index=False, encoding="utf-8-sig")
table2.to_csv(TAB / "table2_robustness.csv", index=False, encoding="utf-8-sig")
coefs.to_csv(TAB / "event_study_coefs.csv", index=False, encoding="utf-8-sig")
(TAB / "did_results.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(l for l in lines if not l.startswith((" ", "=", "-")) and "Parameter" not in l))
print("\n表 1：\n" + table1.to_string(index=False))
