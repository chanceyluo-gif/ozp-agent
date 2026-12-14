import json
from pathlib import Path
import geopandas as gpd
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"


def load_clean_layers():
    zone_path = OUTPUT_DIR / "sst2_zone_clean_2326.geojson"
    bhc_path = OUTPUT_DIR / "sst2_bhc_clean_2326.geojson"
    if not zone_path.exists() or not bhc_path.exists():
        raise FileNotFoundError("❌ 缺少清洗后的 GeoJSON 文件，请先成功运行 step1_clean_and_audit.py")
    gdf_zone = gpd.read_file(zone_path)
    gdf_bhc = gpd.read_file(bhc_path)
    return gdf_zone, gdf_bhc


def inspect_bhc_categories(gdf_bhc: gpd.GeoDataFrame):
    """查看 BHC 图层到底包含哪些管制类型 (BHC_TYPE) 与取值 (BHC_VALUE)"""
    print("\n🔍 【BHC 管制类型盘点】")
    type_col = "BHC_TYPE" if "BHC_TYPE" in gdf_bhc.columns else None
    val_col = "BHC_VALUE" if "BHC_VALUE" in gdf_bhc.columns else None

    if type_col and val_col:
        summary = (
            gdf_bhc.groupby([type_col, val_col], dropna=False, as_index=False)
            .agg(多边形数量=("geometry", "count"), 总面积_公顷=("geometry", lambda s: round(s.area.sum() / 10000, 2)))
            .sort_values(by="总面积_公顷", ascending=False)
        )
        print(summary.to_string(index=False))
    else:
        print("未找到标准 BHC_TYPE / BHC_VALUE 字段，现有字段为：", list(gdf_bhc.columns))


def query_parcel_constraints(parcel_index: int, gdf_zone: gpd.GeoDataFrame, gdf_bhc: gpd.GeoDataFrame) -> dict:
    """
    输入地块行号 (parcel_index)，返回该地块的分区信息及与 BHC 管制图层的精确空间重叠结果。
    """
    if parcel_index < 0 or parcel_index >= len(gdf_zone):
        raise IndexError(f"地块编号 {parcel_index} 超出范围 (0 ~ {len(gdf_zone) - 1})")

    parcel = gdf_zone.iloc[[parcel_index]].copy()
    parcel_geom = parcel.geometry.iloc[0]
    parcel_area_sqm = float(parcel_geom.area)

    zone_info = {
        "parcel_index": int(parcel_index),
        "zone_label": str(parcel.get("ZONE_LABEL", pd.Series([""])).iloc[0]),
        "clean_zone_name": str(parcel.get("CLEAN_ZONE_NAME", pd.Series([""])).iloc[0]),
        "area_sqm": round(parcel_area_sqm, 2),
        "area_ha": round(parcel_area_sqm / 10000.0, 4),
    }

    # 用空间索引快速筛选可能相交的 BHC 多边形，再做精确交集计算
    candidates = gdf_bhc[gdf_bhc.intersects(parcel_geom)]
    overlaps = []

    for idx, row in candidates.iterrows():
        inter_geom = parcel_geom.intersection(row.geometry)
        inter_area_sqm = float(inter_geom.area)
        if inter_area_sqm > 1e-3:  # 过滤掉 0.001 ㎡ 以下的极微边角误差
            overlaps.append({
                "bhc_row_id": int(idx),
                "bhc_type": str(row.get("BHC_TYPE", "")),
                "bhc_value": str(row.get("BHC_VALUE", "")),
                "overlap_sqm": round(inter_area_sqm, 2),
                "overlap_pct_of_parcel": round(inter_area_sqm / parcel_area_sqm * 100, 2),
            })

    overlaps.sort(key=lambda x: x["overlap_sqm"], reverse=True)
    return {
        "parcel": zone_info,
        "bhc_overlaps_count": len(overlaps),
        "bhc_overlaps": overlaps,
    }


def main():
    gdf_zone, gdf_bhc = load_clean_layers()
    inspect_bhc_categories(gdf_bhc)

    print("\n🧪 【抽样测试前 5 块地的空间约束重叠结果】")
    sample_results = []
    for i in range(min(5, len(gdf_zone))):
        res = query_parcel_constraints(i, gdf_zone, gdf_bhc)
        sample_results.append(res)
        p = res["parcel"]
        print(f"\n- 地块 #{p['parcel_index']} | 分区: {p['clean_zone_name']} | 面积: {p['area_ha']} ha")
        if not res["bhc_overlaps"]:
            print("  无 BHC 重叠记录")
        else:
            for ov in res["bhc_overlaps"]:
                print(
                    f"  重叠 -> 类型: {ov['bhc_type']} | 数值/规则: {ov['bhc_value']} | "
                    f"重叠面积: {ov['overlap_sqm']} ㎡ (占该地块 {ov['overlap_pct_of_parcel']}%)"
                )

    with open(OUTPUT_DIR / "sample_spatial_check.json", "w", encoding="utf-8") as f:
        json.dump(sample_results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 抽样空间核查结果已保存至: {OUTPUT_DIR / 'sample_spatial_check.json'}")


if __name__ == "__main__":
    main()