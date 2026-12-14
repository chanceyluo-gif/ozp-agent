import os
import re
import json
from pathlib import Path
import geopandas as gpd
import pandas as pd

# 1. 自动定位 data\S_STT_2 下的核心 JSON 文件
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "S_STT_2"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

def find_file(filename: str) -> Path:
    matches = list(DATA_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"❌ 未在 {DATA_DIR} 下找到 {filename}，请检查文件位置。")
    return matches[0]

def clean_spaces(val):
    if pd.isna(val) or val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()

def load_esri_or_geojson(filepath: Path) -> gpd.GeoDataFrame:
    """兼容读取规划署导出的 Esri JSON 或标准 GeoJSON，并强制统一为 EPSG:2326 (HK1980 Grid)"""
    try:
        gdf = gpd.read_file(filepath)
    except Exception:
        # 兜底解析 Esri JSON 格式
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        gdf = gpd.GeoDataFrame.from_features(raw.get("features", []))
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=2326)
    elif gdf.crs.to_epsg() != 2326:
        gdf = gdf.to_crs(epsg=2326)
    return gdf

def main():
    print("🚀 开始扫描并清洗新田科技城 (S/STT/2) 法定空间数据...\n")

    plan_file = find_file("PLAN_SCHEME_AREA.json")
    zone_file = find_file("ZONE.json")
    bhc_file = find_file("BHC.json")

    print(f"📂 已定位文件:\n  - 规划范围: {plan_file.relative_to(BASE_DIR)}\n  - 土地分区: {zone_file.relative_to(BASE_DIR)}\n  - 高度/NBA: {bhc_file.relative_to(BASE_DIR)}\n")

    # 读取三个图层
    gdf_plan = load_esri_or_geojson(plan_file)
    gdf_zone = load_esri_or_geojson(zone_file)
    gdf_bhc = load_esri_or_geojson(bhc_file)

    # 2. 清洗 ZONE.json 脏数据（重点修复双空格与空白字符串）
    dirty_count = 0
    for col in ["ZONE_LABEL", "DESC_ENG", "SPUSE_ENG"]:
        if col in gdf_zone.columns:
            before = gdf_zone[col].fillna("").astype(str)
            after = before.apply(clean_spaces)
            dirty_count += (before != after).sum()
            gdf_zone[col] = after

    # 生成标准化组合分区名称（例如 OU - INNOVATION AND TECHNOLOGY）
    def make_full_zone(row):
        lbl = row.get("ZONE_LABEL", "")
        sp = row.get("SPUSE_ENG", "")
        return f"{lbl} ({sp})" if sp else lbl

    gdf_zone["CLEAN_ZONE_NAME"] = gdf_zone.apply(make_full_zone, axis=1)
    gdf_zone["CALC_AREA_SQM"] = gdf_zone.geometry.area
    gdf_zone["CALC_AREA_HA"] = gdf_zone["CALC_AREA_SQM"] / 10000.0

    # 3. 清洗 BHC.json
    for col in gdf_bhc.select_dtypes(include="object").columns:
        gdf_bhc[col] = gdf_bhc[col].apply(clean_spaces)
    gdf_bhc["CALC_AREA_HA"] = gdf_bhc.geometry.area / 10000.0

    # 4. 1,004 公顷总面积闭环校验
    total_scheme_ha = gdf_plan.geometry.area.sum() / 10000.0
    total_zoned_ha = gdf_zone["CALC_AREA_HA"].sum()
    unzoned_road_ha = total_scheme_ha - total_zoned_ha

    print("=" * 65)
    print("📊 【新田科技城 S/STT/2 空间数据体检报告】")
    print("=" * 65)
    print(f"✅ 脏数据清洗完成: 共自动修复 {dirty_count} 处多余空格/格式异常字段")
    print(f"📐 法定规划区总面积 (PLAN_SCHEME_AREA): {total_scheme_ha:,.2f} 公顷 (官方基准: ~1,004.00 ha)")
    print(f"🟩 已划定土地分区总面积 (ZONE 汇总):   {total_zoned_ha:,.2f} 公顷 ({len(gdf_zone)} 个地块多边形)")
    print(f"🛣️  未单列分区 (主要为道路及预留走廊): {unzoned_road_ha:,.2f} 公顷 (占比 {unzoned_road_ha/total_scheme_ha*100:.1f}%)")
    print("-" * 65)

    # 5. 按清洗后的分区类别汇总面积
    summary = (
        gdf_zone.groupby(["ZONE_LABEL", "CLEAN_ZONE_NAME"], as_index=False)
        .agg(地块数量=("CALC_AREA_HA", "count"), 总面积_公顷=("CALC_AREA_HA", "sum"))
        .sort_values(by="总面积_公顷", ascending=False)
    )
    summary["占总区比例_%"] = (summary["总面积_公顷"] / total_scheme_ha * 100).round(2)
    summary["总面积_公顷"] = summary["总面积_公顷"].round(2)

    print("📋 【各类法定土地分区面积明细（清洗后）】")
    print(summary.to_string(index=False))
    print("-" * 65)

    # 6. 检查 BHC 图层字段与类别
    print(f"🏗️  【建筑物高度及 NBA 管制图层 (BHC)】共 {len(gdf_bhc)} 个多边形，字段列表: {list(gdf_bhc.columns)}")
    bhc_cols = [c for c in gdf_bhc.columns if c not in ["geometry", "CALC_AREA_HA"]]
    print("BHC 前 5 条样本属性预览:")
    print(gdf_bhc[bhc_cols].head(5).to_string(index=False))
    print("=" * 65)

    # 7. 导出清洗后的标准化 GeoJSON（EPSG:2326 供空间计算，EPSG:4326 供未来地图可视化）
    gdf_zone.to_file(OUTPUT_DIR / "sst2_zone_clean_2326.geojson", driver="GeoJSON")
    gdf_bhc.to_file(OUTPUT_DIR / "sst2_bhc_clean_2326.geojson", driver="GeoJSON")
    gdf_plan.to_file(OUTPUT_DIR / "sst2_plan_clean_2326.geojson", driver="GeoJSON")
    summary.to_csv(OUTPUT_DIR / "sst2_zone_summary.csv", index=False, encoding="utf-8-sig")

    print(f"\n🎉 全部完成！清洗后的标准数据已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()