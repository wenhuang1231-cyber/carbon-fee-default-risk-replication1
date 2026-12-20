"""
上傳前檢查：確認資料包裡沒有 TEJ 原始資料，並列出還沒填寫的〔〕。
執行方式：在資料包根目錄執行 python check_before_upload.py
回傳值：沒有任何問題時為 0，否則為 1。
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}

# TEJ 下載檔的特徵欄位：CSV 第一列出現任一個，就視為 TEJ 資料
TEJ_HEADER_MARKERS = ["市值(百萬元)", "日報酬率", "財報發布日", "TEJ產業_名稱", "TSE上市日"]
TEJ_NAME_PREFIXES = ("company", "fin_quarterly", "mv_", "return_")
# 這些檔案本來就會提到〔〕或 TEJ 欄位名稱，不算問題
PLACEHOLDER_EXEMPT = {"check_before_upload.py"}


def files():
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts):
            yield p


def first_line(p):
    for enc in ("utf-8-sig", "cp950"):
        try:
            with open(p, encoding=enc) as f:
                return f.readline()
        except UnicodeDecodeError:
            continue
    return ""


problems, todos = [], []
for p in files():
    rel = p.relative_to(ROOT).as_posix()
    if rel.startswith("data/raw/tej/") and p.name != "README.md":
        problems.append(f"TEJ 資料夾內有檔案：{rel}")
        continue
    if p.suffix.lower() == ".csv":
        head = first_line(p)
        hit = [m for m in TEJ_HEADER_MARKERS if m in head]
        if hit or p.name.lower().startswith(TEJ_NAME_PREFIXES):
            problems.append(f"疑似 TEJ 原始資料：{rel}（{'、'.join(hit) or '檔名'}）")
    if p.suffix.lower() == ".ipynb":
        import json
        nb = json.loads(p.read_text(encoding="utf-8"))
        n_out = sum(len(c.get("outputs", [])) for c in nb.get("cells", []))
        src = "".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        if n_out:
            problems.append(f"notebook 含 {n_out} 個輸出（可能含 TEJ 數值），請清除輸出：{rel}")
        if "/content/drive" in src:
            problems.append(f"notebook 含 Google Drive 路徑：{rel}")
    if p.name.startswith("panel_") or p.name == "monthly_DD_panel.csv":
        problems.append(f"中間檔含 TEJ 數值，不應上傳：{rel}")
    if p.suffix.lower() in {".md", ".py", ".yaml", ".txt", ""} and p.name not in PLACEHOLDER_EXEMPT:
        text = p.read_text(encoding="utf-8", errors="ignore")
        n = text.count("〔")
        if n:
            todos.append(f"{rel}：{n} 處")

size_mb = sum(p.stat().st_size for p in files()) / 1e6

print("=== 上傳前檢查 ===")
print(f"資料包大小：{size_mb:.1f} MB")
print("\n[TEJ 授權資料]")
print("\n".join("  ✗ " + x for x in problems) if problems else "  ✓ 沒有發現 TEJ 原始資料")
print("\n[尚未填寫的〔〕]")
print("\n".join("  • " + x for x in todos) if todos else "  ✓ 全部已填寫")
if problems:
    print("\n請先移除上述 TEJ 檔案再上傳。")
sys.exit(1 if problems or todos else 0)
