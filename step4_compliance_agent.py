import json
from pathlib import Path
import geopandas as gpd
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"


def load_resources():
    zone_path = OUTPUT_DIR / "sst2_zone_clean_2326.geojson"
    bhc_path = OUTPUT_DIR / "sst2_bhc_clean_2326.geojson"
    pdf_pages_path = OUTPUT_DIR / "sst2_pdf_pages.json"

    for p in [zone_path, bhc_path, pdf_pages_path]:
        if not p.exists():
            raise FileNotFoundError(f"❌ 缺少前置文件 {p}，请先按顺序运行 step1 ~ step3。")

    gdf_zone = gpd.read_file(zone_path)
    gdf_bhc = gpd.read_file(bhc_path)
    with open(pdf_pages_path, "r", encoding="utf-8") as f:
        pdf_pages = json.load(f)
    return gdf_zone, gdf_bhc, pdf_pages


def get_spatial_check(parcel_index: int, gdf_zone: gpd.GeoDataFrame, gdf_bhc: gpd.GeoDataFrame) -> dict:
    if parcel_index < 0 or parcel_index >= len(gdf_zone):
        raise IndexError(f"地块编号 {parcel_index} 超出范围 (0 ~ {len(gdf_zone) - 1})")

    parcel = gdf_zone.iloc[[parcel_index]].copy()
    parcel_geom = parcel.geometry.iloc[0]
    parcel_area_sqm = float(parcel_geom.area)

    zone_label = str(parcel.get("ZONE_LABEL", pd.Series([""])).iloc[0])
    clean_zone_name = str(parcel.get("CLEAN_ZONE_NAME", pd.Series([""])).iloc[0])

    candidates = gdf_bhc[gdf_bhc.intersects(parcel_geom)]
    overlaps = []
    for idx, row in candidates.iterrows():
        inter_area_sqm = float(parcel_geom.intersection(row.geometry).area)
        if inter_area_sqm > 1e-3:
            overlaps.append({
                "bhc_row_id": int(idx),
                "bhc_type": str(row.get("BHC_TYPE", "")),
                "bhc_value": str(row.get("BHC_VALUE", "")),
                "overlap_sqm": round(inter_area_sqm, 2),
                "overlap_pct": round(inter_area_sqm / parcel_area_sqm * 100, 2),
            })

    overlaps.sort(key=lambda x: x["overlap_sqm"], reverse=True)
    return {
        "parcel_index": int(parcel_index),
        "zone_label": zone_label,
        "clean_zone_name": clean_zone_name,
        "area_sqm": round(parcel_area_sqm, 2),
        "area_ha": round(parcel_area_sqm / 10000.0, 4),
        "bhc_overlaps": overlaps,
    }


def search_pdf_rules(zone_label: str, clean_zone_name: str, pdf_pages: list, max_snippets: int = 3) -> dict:
    """根据分区标签或名称检索 PDF 中命中的页码与关键段落片段"""
    queries = []
    upper_clean = clean_zone_name.upper()
    if "INNOVATION AND TECHNOLOGY" in upper_clean:
        queries.append("INNOVATION AND TECHNOLOGY")
    if "RAILWAY" in upper_clean or "TRANSPORT" in upper_clean:
        queries.extend(["RAILWAY", "PUBLIC TRANSPORT"])
    if zone_label.upper() == "GB" or "GREEN BELT" in upper_clean:
        queries.append("GREEN BELT")
    if not queries and zone_label:
        queries.append(zone_label.upper())

    matched_pages = []
    snippets = []

    for item in pdf_pages:
        page_num = item["page"]
        text = item["text"]
        upper_text = text.upper()
        if any(q in upper_text for q in queries):
            matched_pages.append(page_num)
            if len(snippets) < max_snippets:
                # 截取包含关键词附近的一段原文作为证据摘录
                pos = -1
                for q in queries:
                    p = upper_text.find(q)
                    if p != -1:
                        pos = p
                        break
                start = max(0, pos - 180) if pos != -1 else 0
                end = min(len(text), start + 520)
                snippets.append({
                    "page": page_num,
                    "excerpt": text[start:end].replace("\n", " ").strip()
                })

    return {
        "search_terms": queries,
        "matched_pages": matched_pages,
        "snippets": snippets,
    }


def build_compliance_report(parcel_index: int, gdf_zone, gdf_bhc, pdf_pages) -> dict:
    spatial = get_spatial_check(parcel_index, gdf_zone, gdf_bhc)
    rules = search_pdf_rules(spatial["zone_label"], spatial["clean_zone_name"], pdf_pages)

    # 提炼合规审查风险提示（规则化预检）
    risk_flags = []
    for ov in spatial["bhc_overlaps"]:
        if ov["bhc_type"].upper() == "NBA":
            risk_flags.append(
                f"⚠️ 触及非建筑用地 (NBA) 管制，重叠 {ov['overlap_sqm']} ㎡（占该地块 {ov['overlap_pct']}%），需核查退线与禁建/限制条件。"
            )
        elif ov["bhc_type"].upper().startswith("BHC"):
            risk_flags.append(
                f"📏 涉及高度/楼宇管制 ({ov['bhc_type']} = {ov['bhc_value']})，重叠 {ov['overlap_sqm']} ㎡（占 {ov['overlap_pct']}%），需核对图则高度限值与豁免条款。"
            )

    if spatial["zone_label"].upper() == "GB":
        risk_flags.append(
            "🚫 属于绿化地带 (Green Belt)，一般推定不准进行发展，若涉及建设需重点核查法定用途与城规会申请门槛。"
        )

    if not spatial["bhc_overlaps"]:
        risk_flags.append("ℹ️ 当前 BHC 图层中未检出与该地块的几何重叠记录，仍需结合图则注释与规划大纲核对一般管制。")

    return {
        "spatial_facts": spatial,
        "risk_flags": risk_flags,
        "rule_references": rules,
    }


def pick_representative_parcels(gdf_zone: gpd.GeoDataFrame) -> list:
    """自动挑出 OU(I&T)、交通类 OU、以及 GB 各 1 块典型地块做演示"""
    picked = []
    conditions = [
        ("创科用地 OU(I&T)", gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False)),
        ("交通相关 OU", gdf_zone["CLEAN_ZONE_NAME"].str.contains("RAILWAY|TRANSPORT", case=False, na=False)),
        ("绿化地带 GB", gdf_zone["ZONE_LABEL"].str.upper() == "GB"),
    ]
    for title, cond in conditions:
        matched = gdf_zone[cond]
        if not matched.empty:
            # 挑面积最大的一块作为代表
            best_idx = int(matched.geometry.area.idxmax())
            picked.append((title, best_idx))
    return picked


def main():
    gdf_zone, gdf_bhc, pdf_pages = load_resources()
    targets = pick_representative_parcels(gdf_zone)

    reports = []
    print("🧭 【新田科技城 S/STT/2 合规审查原型报告（重点聚焦：创科 + 交通 + GB红线）】\n")

    for title, idx in targets:
        rep = build_compliance_report(idx, gdf_zone, gdf_bhc, pdf_pages)
        reports.append({"focus_cluster": title, **rep})
        sp = rep["spatial_facts"]
        rr = rep["rule_references"]

        print("=" * 70)
        print(f"📌 重点样本 [{title}] -> 地块行号 #{sp['parcel_index']} | 分区: {sp['clean_zone_name']}")
        print(f"   面积: {sp['area_ha']} ha ({sp['area_sqm']:,.2f} ㎡)")
        print("   【空间与合规预检提示】")
        for rf in rep["risk_flags"]:
            print(f"     - {rf}")
        print(f"   【PDF 规则检索】检索词: {rr['search_terms']} | 命中页码: {rr['matched_pages'][:10]}")
        for sn in rr["snippets"][:1]:
            print(f"     · 第 {sn['page']} 页摘录: {sn['excerpt'][:220]}...")

    out_path = OUTPUT_DIR / "compliance_prototype_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    print("\n" + "=" * 70)
    print(f"✅ 合规审查原型报告已保存至: {out_path}")


if __name__ == "__main__":
    main()