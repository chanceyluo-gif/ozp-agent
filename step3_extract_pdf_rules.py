import re
import json
from pathlib import Path
import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S_STT_2"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def find_pdf() -> Path:
    # 优先找 s_stt_2_e.pdf（英文法定图则注释与说明书）
    matches = list(DATA_DIR.rglob("*stt*2*e*.pdf"))
    if not matches:
        matches = list((DATA_DIR / "Notes Explanatory Statement").rglob("*.pdf"))
    if not matches:
        raise FileNotFoundError("❌ 未找到新田科技城英文图则 PDF，请检查 data/S_STT_2 文件夹。")
    return matches[0]


def main():
    pdf_path = find_pdf()
    print(f"📖 正在读取法定图则 PDF: {pdf_path.relative_to(BASE_DIR)}")

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"📄 总页数: {total_pages} 页\n")

    pages_data = []
    target_keywords = {
        "OU_IT": ["INNOVATION AND TECHNOLOGY"],
        "TRANSPORT": ["RAILWAY", "PUBLIC TRANSPORT", "TRANSPORT INTERCHANGE"],
        "GREEN_BELT": ["GREEN BELT"],
        "COVERING_NOTES": ["COVERING NOTES", "NOTES"],
    }
    hit_pages = {k: [] for k in target_keywords}

    for page_idx in range(total_pages):
        page_num = page_idx + 1
        text = doc[page_idx].get_text("text")
        clean_text = re.sub(r"[ \t]+", " ", text).strip()

        pages_data.append({
            "page": page_num,
            "text": clean_text
        })

        upper_text = clean_text.upper()
        for key, kw_list in target_keywords.items():
            if any(kw in upper_text for kw in kw_list):
                hit_pages[key].append(page_num)

    # 保存全量按页索引的 JSON（供后续精准引用页码与原文检索）
    out_json = OUTPUT_DIR / "sst2_pdf_pages.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, ensure_ascii=False, indent=2)

    print("🎯 【核心关注模块在 PDF 中的页码分布】")
    for k, pages in hit_pages.items():
        print(f"  - {k:<16}: 共命中 {len(pages):>2} 页 -> 页码: {pages[:15]}{' ...' if len(pages) > 15 else ''}")

    # 自动生成一份便于审阅的“核心法条原文摘录包”，聚焦前 45 页（Notes 与用途表主要集中在前部）
    notes_excerpt = [p for p in pages_data if p["page"] <= 45]
    out_notes = OUTPUT_DIR / "sst2_notes_first45p.json"
    with open(out_notes, "w", encoding="utf-8") as f:
        json.dump(notes_excerpt, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 全文页码索引已保存至: {out_json}")
    print(f"✅ 前 45 页《注释与用途表》提取包已保存至: {out_notes}")


if __name__ == "__main__":
    main()