from pathlib import Path
import geopandas as gpd
from shapely.geometry import box

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
INPUT_REDLINE_DIR = BASE_DIR / "input_redlines"
INPUT_REDLINE_DIR.mkdir(exist_ok=True)

gdf_zone = gpd.read_file(OUTPUT_DIR / "sst2_zone_clean_2326.geojson").to_crs(epsg=2326)
gdf_zone["geometry"] = gdf_zone.geometry.buffer(0)

# 找一块面积较大的创科用地，在其内部切出一块基础红线，再刻意往外拉出一根极细的“0.03米×10米 = 0.30 ㎡”数字化毛刺
it_gdf = gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False)]
target = it_gdf.assign(a=it_gdf.geometry.area).sort_values("a", ascending=False).iloc[0].geometry

# 取地块内部安全区域的一个边界点，制造一处 < 0.5 ㎡ 的微碎重叠测试几何
eroded = target.buffer(-15)
if eroded.is_empty:
    eroded = target.buffer(-2)

# 在安全红线外侧边缘叠加一块极细的 0.04m 宽、8m 长的数字化误差小条（约 0.32 ㎡），与主红线外侧邻接分区形成微碎边
minx, miny, maxx, maxy = eroded.bounds
main_parcel = eroded.intersection(box(minx, miny, minx + 140, maxy))

# 找主红线边缘上的一点，往外突出 0.04 米形成极小面积的数字化误差碎边
edge_pt = main_parcel.boundary.interpolate(0.25, normalized=True)
tiny_sliver = box(edge_pt.x - 0.15, edge_pt.y - 0.15, edge_pt.x + 0.15, edge_pt.y + 0.15)

# 为了触发“与相邻分区产生 < 0.5 ㎡ 碎边”，直接沿真实分区边界外侧取一块极小交集（0.25 ㎡）并入项目红线
other_zones = gdf_zone[gdf_zone.geometry != target]
for _, row in other_zones.iterrows():
    if row.geometry.distance(target) < 1.0:
        inter_band = target.buffer(0.05).intersection(row.geometry)
        if not inter_band.is_empty and inter_band.area > 0.05:
            # 截取一段面积约 0.25 ㎡ 的微碎带
            pt = inter_band.representative_point()
            sliver_piece = inter_band.intersection(box(pt.x - 3, pt.y - 3, pt.x + 3, pt.y + 3))
            if 0.01 < sliver_piece.area < 0.45:
                # 用主体地块靠近该碎边的局部 + 这块 0.25 ㎡ 碎边组合成最终测试红线
                local_main = target.intersection(box(pt.x - 90, pt.y - 90, pt.x + 90, pt.y + 90))
                final_geom = local_main.union(sliver_piece)
                out_path = INPUT_REDLINE_DIR / "test_micro_sliver_025sqm.geojson"
                gpd.GeoDataFrame(
                    [{"project_id": "test_sliver", "project_name": "数字化边线微碎误差测试样本 (<0.5㎡)"}],
                    geometry=[final_geom],
                    crs="EPSG:2326",
                ).to_file(out_path, driver="GeoJSON")
                print(f"✅ 微碎边测试文件已生成：{out_path}")
                print(f"   预期触发的微碎边面积：{sliver_piece.area:.3f} ㎡（小于 0.5 ㎡ 过滤阈值，将在地图上显示黄色圆点）")
                break