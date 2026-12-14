import json
from pathlib import Path
import geopandas as gpd
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"


def load_data():
    gdf_zone = gpd.read_file(OUTPUT_DIR / "sst2_zone_clean_2326.geojson")
    gdf_bhc = gpd.read_file(OUTPUT_DIR / "sst2_bhc_clean_2326.geojson")
    with open(OUTPUT_DIR / "sst2_pdf_pages.json", "r", encoding="utf-8") as f:
        pdf_pages = json.load(f)
    return gdf_zone, gdf_bhc, pdf_pages


def inspect_parcel(parcel_index: int, gdf_zone: gpd.GeoDataFrame, gdf_bhc: gpd.GeoDataFrame, pdf_pages: list) -> dict:
    if parcel_index < 0 or parcel_index >= len(gdf_zone):
        return {"error": f"地块编号 {parcel_index} 超出范围 (合法范围: 0 ~ {len(gdf_zone) - 1})"}

    row = gdf_zone.iloc[parcel_index]
    geom = row.geometry
    area_sqm = float(geom.area)
    zone_label = str(row.get("ZONE_LABEL", ""))
    clean_name = str(row.get("CLEAN_ZONE_NAME", ""))

    # 空间相交检查（注意：把重叠面积 < 0.01 ㎡ 的微弱/擦边情况单独标出，避免 0.0 ㎡ 误导）
    overlaps = []
    for idx, b_row in gdf_bhc[gdf_bhc.intersects(geom)].iterrows():
        inter_area = float(geom.intersection(b_row.geometry).area)
        if inter_area > 1e-4:
            pct = inter_area / area_sqm * 100 if area_sqm > 0 else 0
            overlaps.append({
                "bhc_type": str(b_row.get("BHC_TYPE", "")),
                "bhc_value": str(b_row.get("BHC_VALUE", "")),
                "overlap_sqm": round(inter_area, 2),
                "overlap_pct": round(pct, 2),
                "is_tiny_or_edge": inter_area < 1.0,
            })
    overlaps.sort(key=lambda x: x["overlap_sqm"], reverse=True)

    # 匹配 PDF 页码
    terms = []
    u_name = clean_name.upper()
    if "INNOVATION AND TECHNOLOGY" in u_name:
        terms.append("INNOVATION AND TECHNOLOGY")
    if "RAILWAY" in u_name or "TRANSPORT" in u_name:
        terms.extend(["RAILWAY", "PUBLIC TRANSPORT"])
    if zone_label.upper() == "GB":
        terms.append("GREEN BELT")
    if not terms and zone_label:
        terms.append(zone_label.upper())

    hit_pages = [p["page"] for p in pdf_pages if any(t in p["text"].upper() for t in terms)]

    return {
        "parcel_index": int(parcel_index),
        "zone_label": zone_label,
        "clean_zone_name": clean_name,
        "area_ha": round(area_sqm / 10000.0, 4),
        "area_sqm": round(area_sqm, 2),
        "overlaps": overlaps,
        "pdf_terms": terms,
        "pdf_pages": hit_pages,
    }


def print_parcel_card(info: dict):
    if "error" in info:
        print(f"❌ {info['error']}")
        return

    print("\n" + "-" * 68)
    print(f"📍 地块 #{info['parcel_index']} | 分区: {info['clean_zone_name']} ({info['zone_label']})")
    print(f"📐 面积: {info['area_ha']} 公顷 ({info['area_sqm']:,.2f} ㎡)")

    if not info["overlaps"]:
        print("🟢 BHC/NBA 空间叠加: 无重叠")
    else:
        print("🟠 BHC/NBA 空间叠加明细:")
        for ov in info["overlaps"]:
            edge_note = " [提示: 重叠极小/疑为边线接触，需放大核图]" if ov["is_tiny_or_edge"] else ""
            print(f"   - {ov['bhc_type']} = {ov['bhc_value']} | 重叠 {ov['overlap_sqm']} ㎡ ({ov['overlap_pct']}%){edge_note}")

    print(f"📘 相关 PDF 关键词: {info['pdf_terms']} | 命中页码: {info['pdf_pages']}")
    print("-" * 68)


def list_parcels_by_keyword(keyword: str, gdf_zone: gpd.GeoDataFrame, top_n: int = 10):
    mask = (
        gdf_zone["CLEAN_ZONE_NAME"].str.contains(keyword, case=False, na=False)
        | gdf_zone["ZONE_LABEL"].str.contains(keyword, case=False, na=False)
    )
    sub = gdf_zone[mask].copy()
    if sub.empty:
        print(f"⚠️ 没有找到包含关键词 '{keyword}' 的地块。")
        return
    sub["area_ha"] = sub.geometry.area / 10000.0
    sub = sub.sort_values(by="area_ha", ascending=False).head(top_n)
    print(f"\n🔎 关键词 '{keyword}' 匹配到 {mask.sum()} 块地，按面积列出前 {len(sub)} 块:")
    for idx, r in sub.iterrows():
        print(f"   编号 #{idx:<3} | {r['CLEAN_ZONE_NAME']:<48} | {r['area_ha']:.2f} ha")


def run_benchmark_tests(gdf_zone, gdf_bhc, pdf_pages):
    print("\n" + "=" * 72)
    print("🧪 【开始运行 8 道真实场景测试用例 —— 检验系统能力与暴露薄弱点】")
    print("=" * 72)

    test_cases = [
        ("T1 创科典型地块深度核查", 1, "看创科地块是否同时涉及高度管制与 NBA 走廊"),
        ("T2 交通枢纽地块核查", 119, "看铁路/公共运输总站类地块是否有 BHC 压线"),
        ("T3 GB 绿化地带边界陷阱测试", 122, "观察之前出现的 0.0 ㎡ 面积陷阱是否被识别与提示"),
        ("T4 越界编号容错测试", 99999, "看系统遇到不存在的地块编号是否优雅报错而非崩溃"),
        ("T5 负数编号容错测试", -5, "看系统遇到非法输入时的防呆表现"),
    ]

    passed = 0
    for name, pid, desc in test_cases:
        print(f"\n▶ {name}（目的：{desc}）")
        info = inspect_parcel(pid, gdf_zone, gdf_bhc, pdf_pages)
        print_parcel_card(info)
        passed += 1

    # T6 ~ T8: 批量统计与检索测试
    it_count = gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False).sum()
    gb_count = (gdf_zone["ZONE_LABEL"].str.upper() == "GB").sum()
    transport_count = gdf_zone["CLEAN_ZONE_NAME"].str.contains("RAILWAY|TRANSPORT", case=False, na=False).sum()

    print("\n▶ T6~T8 重点类别覆盖度抽检:")
    print(f"   - T6 创科 (OU I&T) 可查地块数: {it_count} 块")
    print(f"   - T7 交通相关 OU 可查地块数: {transport_count} 块")
    print(f"   - T8 绿化地带 (GB) 可查地块数: {gb_count} 块")

    print("\n" + "=" * 72)
    print("⚠️ 【当前原型（v0.5 离线规则+空间版）的 4 个明显短板（面试/迭代重点）】")
    print("1. 只有'页码和摘录'，还没接大模型自动总结'常准/须申请/备注豁免'；")
    print("2. 只能按'地块行号（#0, #1...）'查，还不支持按'图则上的具体地段编号/中文地名/坐标'直接搜；")
    print("3. 尚未纳入道路用地（未单列分区部分）及周边河套/牛潭尾/三宝树联动范围；")
    print("4. 遇到微弱/边线接触重叠时，只能提示'需放大核图'，尚无自动剔除微碎多边形的阈值规则。")
    print("=" * 72)


def interactive_loop(gdf_zone, gdf_bhc, pdf_pages):
    print("\n🎮 【进入交互查地块模式】")
    print("可用指令:")
    print("  - 输入数字（如 1、119、122）：查看该地块的详细空间约束与 PDF 规则页码")
    print("  - 输入 's 关键词'（如 s I&T / s RAILWAY / s GB）：按关键词搜地块编号")
    print("  - 输入 'test'：重新跑一遍 8 道测试用例")
    print("  - 输入 'q'：退出交互模式\n")

    while True:
        cmd = input("请输入指令 > ").strip()
        if not cmd:
            continue
        if cmd.lower() in ["q", "quit", "exit"]:
            print("👋 已退出交互模式。")
            break
        if cmd.lower() == "test":
            run_benchmark_tests(gdf_zone, gdf_bhc, pdf_pages)
            continue
        if cmd.lower().startswith("s "):
            kw = cmd[2:].strip()
            list_parcels_by_keyword(kw, gdf_zone)
            continue
        if cmd.lstrip("-").isdigit():
            info = inspect_parcel(int(cmd), gdf_zone, gdf_bhc, pdf_pages)
            print_parcel_card(info)
        else:
            print("💡 提示：请输入地块数字编号、's 关键词'、'test' 或 'q'。")


def main():
    gdf_zone, gdf_bhc, pdf_pages = load_data()
    run_benchmark_tests(gdf_zone, gdf_bhc, pdf_pages)
    interactive_loop(gdf_zone, gdf_bhc, pdf_pages)


if __name__ == "__main__":
    main()