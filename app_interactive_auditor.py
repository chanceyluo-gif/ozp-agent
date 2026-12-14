import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
import geopandas as gpd
import pandas as pd
import streamlit as st
import folium
from folium.plugins import Draw
from streamlit_folium import st_folium
from shapely.geometry import shape, box
from shapely.ops import unary_union

# 尝试导入新版 google-genai SDK
try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except Exception:
    HAS_GENAI = False

st.set_page_config(
    page_title="HK OZP Redline Compliance Agent v3.0 (S/STT/2)",
    page_icon="🗺️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
load_dotenv(dotenv_path=BASE_DIR / ".env")

MIN_OVERLAP_SQM = 0.5
ADJACENCY_BUFFER_M = 25.0

if "draw_reset_id" not in st.session_state:
    st.session_state["draw_reset_id"] = 0
if "agent_history" not in st.session_state:
    st.session_state["agent_history"] = []
if "last_audited_key" not in st.session_state:
    st.session_state["last_audited_key"] = ""


def safe_union(geom_series):
    valid = geom_series.buffer(0)
    if hasattr(valid, "union_all"):
        return valid.union_all()
    return valid.unary_union


def to_clean_4326_geojson(geom_2326):
    if geom_2326 is None or geom_2326.is_empty:
        return None
    g4326 = gpd.GeoSeries([geom_2326], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
    return g4326.__geo_interface__


@st.cache_resource
def load_base_data():
    gdf_plan = gpd.read_file(OUTPUT_DIR / "sst2_plan_clean_2326.geojson").to_crs(epsg=2326)
    gdf_zone = gpd.read_file(OUTPUT_DIR / "sst2_zone_clean_2326.geojson").to_crs(epsg=2326)
    gdf_bhc = gpd.read_file(OUTPUT_DIR / "sst2_bhc_clean_2326.geojson").to_crs(epsg=2326)

    gdf_plan["geometry"] = gdf_plan.geometry.buffer(0)
    gdf_zone["geometry"] = gdf_zone.geometry.buffer(0)
    gdf_bhc["geometry"] = gdf_bhc.geometry.buffer(0)

    with open(OUTPUT_DIR / "sst2_pdf_pages.json", "r", encoding="utf-8") as f:
        pdf_pages = json.load(f)

    plan_union = safe_union(gdf_plan.geometry)
    zone_union = safe_union(gdf_zone.geometry)

    plan_4326 = gdf_plan[["geometry"]].to_crs(epsg=4326)
    zone_4326 = gdf_zone[["ZONE_LABEL", "CLEAN_ZONE_NAME", "CALC_AREA_HA", "geometry"]].copy().to_crs(epsg=4326)
    zone_4326["CALC_AREA_HA"] = zone_4326["CALC_AREA_HA"].round(2)
    bhc_height_4326 = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() != "NBA"][["BHC_TYPE", "BHC_VALUE", "geometry"]].copy().to_crs(epsg=4326)
    bhc_nba_4326 = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() == "NBA"][["BHC_TYPE", "BHC_VALUE", "geometry"]].copy().to_crs(epsg=4326)

    return {
        "gdf_plan": gdf_plan,
        "gdf_zone": gdf_zone,
        "gdf_bhc": gdf_bhc,
        "plan_union": plan_union,
        "zone_union": zone_union,
        "pdf_pages": pdf_pages,
        "plan_4326": plan_4326,
        "zone_4326": zone_4326,
        "bhc_height_4326": bhc_height_4326,
        "bhc_nba_4326": bhc_nba_4326,
    }


@st.cache_resource
def build_realistic_demo_cases(_data):
    gdf_zone = _data["gdf_zone"]
    gdf_bhc = _data["gdf_bhc"]
    cases = {}

    # 案例 1：不规则创科地块（跨多档限高 + 压占局部 NBA）
    it_gdf = gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False)]
    nba_gdf = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() == "NBA"]
    nba_union = safe_union(nba_gdf.geometry) if not nba_gdf.empty else None
    c1 = None
    if not it_gdf.empty and nba_union is not None:
        for _, row in it_gdf.assign(a=it_gdf.geometry.area).sort_values("a", ascending=False).iterrows():
            ov = row.geometry.intersection(nba_union)
            if not ov.is_empty and ov.area > 800:
                pt = ov.representative_point()
                c1 = row.geometry.intersection(box(pt.x - 220, pt.y - 160, pt.x + 220, pt.y + 160))
                break
    if c1 is not None and not c1.is_empty:
        cases["案例 1：创科研发地块（不规则边界 / 跨多档限高+压NBA）"] = c1

    # 案例 2：生态红线微侵占样本（沿开发地块向 GB 绿化带微伸约 4 米）
    gb_gdf = gdf_zone[gdf_zone["ZONE_LABEL"].str.upper() == "GB"]
    dev_gdf = gdf_zone[gdf_zone["ZONE_LABEL"].str.upper().isin(["OU", "R(A)1", "R(A)2", "G/IC"])]
    c2 = None
    if not gb_gdf.empty and not dev_gdf.empty:
        gb_union = safe_union(gb_gdf.geometry)
        best_dev, min_d = None, 1e9
        for _, row in dev_gdf.iterrows():
            d = row.geometry.distance(gb_union)
            if d < min_d and row.geometry.area > 3000:
                min_d = d
                best_dev = row.geometry
        if best_dev is not None:
            edge_protrusion = best_dev.buffer(min_d + 4.0).intersection(gb_union)
            if not edge_protrusion.is_empty:
                p_edge = edge_protrusion.representative_point()
                local_clip = box(p_edge.x - 160, p_edge.y - 160, p_edge.x + 160, p_edge.y + 160)
                c2 = unary_union([best_dev.intersection(local_clip), edge_protrusion.intersection(local_clip)])
    if c2 is not None and not c2.is_empty:
        cases["案例 2：生态红线微侵占样本（向 GB 绿化带微伸约 4 米）"] = c2

    # 案例 3：纯净合规交通枢纽地块
    tr_gdf = gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("RAILWAY|TRANSPORT", case=False, na=False)]
    if not tr_gdf.empty:
        best_tr = tr_gdf.assign(a=tr_gdf.geometry.area).sort_values("a", ascending=False).iloc[0].geometry
        c3 = best_tr.buffer(-1.5) if not best_tr.buffer(-1.5).is_empty else best_tr
        cases["案例 3：交通枢纽合规地块（真实不规则轮廓 / 无红线冲突）"] = c3

    return cases


def lookup_statutory_rules(zone_label: str, clean_zone_name: str, pdf_pages: list) -> dict:
    zl = (zone_label or "").upper()
    u_name = (clean_zone_name or "").upper()
    terms = []
    if "INNOVATION AND TECHNOLOGY" in u_name:
        terms.append("INNOVATION AND TECHNOLOGY")
    elif "RAILWAY" in u_name or "TRANSPORT" in u_name:
        terms.extend(["RAILWAY TERMINUS", "RAILWAY", "PUBLIC TRANSPORT"])
    elif zl == "MRDJ":
        terms.extend(["MAJOR ROAD AND JUNCTION", "MRDJ"])
    elif zl == "OU(A)":
        terms.extend(["AMENITY AREA", "OU(A)"])
    elif zl == "GB":
        terms.append("GREEN BELT")
    elif zl.startswith("CA"):
        terms.append("CONSERVATION AREA")
    elif zl.startswith("R(A)"):
        terms.append("RESIDENTIAL (GROUP A)")
    elif zl.startswith("G/IC"):
        terms.append("GOVERNMENT, INSTITUTION OR COMMUNITY")
    elif zl == "O":
        terms.append("OPEN SPACE")
    elif zl.startswith("V"):
        terms.append("VILLAGE TYPE DEVELOPMENT")
    else:
        m = re.search(r"\((.+)\)", u_name)
        terms.append(m.group(1).strip() if m else zl)

    notes_pages, es_pages, snippets = [], [], []
    for p in pdf_pages:
        pnum, txt = p["page"], p["text"]
        utxt = txt.upper()
        if not any(t in utxt for t in terms):
            continue
        is_toc = ("SCHEDULE OF USES" in utxt and "PAGE" in utxt and "COLUMN 1" not in utxt and pnum <= 10)
        if is_toc:
            continue
        if pnum <= 45:
            if zl == "MRDJ" or ("COLUMN 1" in utxt or "PLANNING INTENTION" in utxt or "REMARKS" in utxt):
                notes_pages.append(pnum)
                if len(snippets) < 3:
                    anchor = utxt.find("PLANNING INTENTION")
                    if anchor == -1:
                        anchor = utxt.find("REMARKS")
                    if anchor == -1:
                        anchor = utxt.find(terms[0])
                    start = max(0, anchor - 60) if anchor != -1 else 0
                    snippets.append({"page": pnum, "excerpt": txt[start:start + 650].replace("\n", " ").strip()})
        else:
            es_pages.append(pnum)

    return {"notes_pages": notes_pages, "explanatory_pages": es_pages[:8], "snippets": snippets}


def run_realtime_audit(red_geom_2326, data: dict, project_intent: str) -> dict:
    red_geom = red_geom_2326.buffer(0)
    gross_area = float(red_geom.area)
    if gross_area < 1.0:
        return {"error": "绘制或导入的多边形面积过小（小于 1 ㎡），请重新闭合绘制有效红线。"}

    is_infra_project = ("交通" in project_intent or "基建" in project_intent)

    gdf_zone = data["gdf_zone"]
    gdf_bhc = data["gdf_bhc"]
    plan_union = data["plan_union"]
    zone_union = data["zone_union"]
    pdf_pages = data["pdf_pages"]

    conflict_layers = {
        "out_of_plan": [],
        "eco_redline": [],
        "road_corridor": [],
        "nba_overlap": [],
        "sliver_points": [],
    }

    out_geom = red_geom.difference(plan_union)
    out_sqm = float(out_geom.area) if not out_geom.is_empty else 0.0
    if out_sqm >= MIN_OVERLAP_SQM:
        conflict_layers["out_of_plan"].append({"label": "超出 S/STT/2 总边界", "sqm": round(out_sqm, 2), "geom": out_geom})
    elif out_sqm > 0:
        conflict_layers["sliver_points"].append({"label": f"总边界碎边 ({out_sqm:.3f} ㎡)", "pt": out_geom.representative_point()})

    in_geom = red_geom.intersection(plan_union)
    unzoned_road_geom = in_geom.difference(zone_union)
    unzoned_road_sqm = float(unzoned_road_geom.area) if not unzoned_road_geom.is_empty else 0.0
    if unzoned_road_sqm >= MIN_OVERLAP_SQM:
        conflict_layers["road_corridor"].append({"label": "未单列道路预留走廊", "sqm": round(unzoned_road_sqm, 2), "geom": unzoned_road_geom})
    elif unzoned_road_sqm > 0:
        conflict_layers["sliver_points"].append({"label": f"道路边界碎边 ({unzoned_road_sqm:.3f} ㎡)", "pt": unzoned_road_geom.representative_point()})

    exclusion_geoms = []
    if out_sqm >= MIN_OVERLAP_SQM:
        exclusion_geoms.append(out_geom)
    if (not is_infra_project) and unzoned_road_sqm >= MIN_OVERLAP_SQM:
        exclusion_geoms.append(unzoned_road_geom)

    zone_summary = {}
    mrdj_sqm_total = 0.0

    for _, row in gdf_zone[gdf_zone.intersects(red_geom)].iterrows():
        inter = red_geom.intersection(row.geometry)
        a = float(inter.area)
        zl, zc = str(row["ZONE_LABEL"]), str(row["CLEAN_ZONE_NAME"])
        if a < MIN_OVERLAP_SQM:
            if a > 0:
                conflict_layers["sliver_points"].append({"label": f"分区 {zl} 碎边 ({a:.3f} ㎡)", "pt": inter.representative_point()})
            continue

        is_eco = zl.upper() in ["GB", "CA", "CA(1)"]
        is_mrdj = zl.upper() == "MRDJ"

        if is_eco:
            exclusion_geoms.append(inter)
            conflict_layers["eco_redline"].append({"label": f"生态红线 {zc}", "sqm": round(a, 2), "geom": inter})
        if is_mrdj:
            mrdj_sqm_total += a
            conflict_layers["road_corridor"].append({"label": "MRDJ 主要道路及路口", "sqm": round(a, 2), "geom": inter})
            if not is_infra_project:
                exclusion_geoms.append(inter)

        key = (zl, zc, is_eco, is_mrdj)
        zone_summary[key] = zone_summary.get(key, 0.0) + a

    zone_breakdown = []
    for (zl, zc, eco, is_mrdj), sqm in sorted(zone_summary.items(), key=lambda x: x[1], reverse=True):
        zone_breakdown.append({
            "zone_label": zl,
            "clean_zone_name": zc,
            "overlap_sqm": round(sqm, 2),
            "overlap_pct": round(sqm / gross_area * 100, 2),
            "is_eco_redline": eco,
            "is_mrdj": is_mrdj,
            "rules": lookup_statutory_rules(zl, zc, pdf_pages),
        })

    bhc_breakdown = []
    nba_sqm = 0.0
    for _, row in gdf_bhc[gdf_bhc.intersects(red_geom)].iterrows():
        inter = red_geom.intersection(row.geometry)
        a = float(inter.area)
        bt, bv = str(row.get("BHC_TYPE", "")), str(row.get("BHC_VALUE", ""))
        if a < MIN_OVERLAP_SQM:
            if a > 0:
                conflict_layers["sliver_points"].append({"label": f"{bt} 碎边 ({a:.3f} ㎡)", "pt": inter.representative_point()})
            continue

        if bt.upper() == "NBA":
            nba_sqm += a
            conflict_layers["nba_overlap"].append({"label": "NBA 非建筑用地", "sqm": round(a, 2), "geom": inter})
            if not is_infra_project:
                exclusion_geoms.append(inter)

        bhc_breakdown.append({
            "bhc_type": bt,
            "bhc_value": bv,
            "overlap_sqm": round(a, 2),
            "overlap_pct": round(a / gross_area * 100, 2),
        })
    bhc_breakdown.sort(key=lambda x: x["overlap_sqm"], reverse=True)

    excl_area = float(unary_union(exclusion_geoms).area) if exclusion_geoms else 0.0
    net_sqm = max(0.0, gross_area - excl_area)

    ring = red_geom.buffer(ADJACENCY_BUFFER_M).difference(red_geom)
    adj_zones = sorted({
        str(r["CLEAN_ZONE_NAME"])
        for _, r in gdf_zone[gdf_zone.intersects(ring)].iterrows()
        if ring.intersection(r.geometry).area >= MIN_OVERLAP_SQM
    })
    adj_road = (ring.intersection(plan_union).difference(zone_union).area >= 10.0) or any("MRDJ" in z for z in adj_zones)

    hard_clashes = []
    interface_notes = []
    matched_notes = []
    remedies = []

    if out_sqm >= MIN_OVERLAP_SQM:
        hard_clashes.append(f"🔴 **越界冲突**：红线超出 S/STT/2 规划区总边界 `{out_sqm:,.1f} ㎡`（`{out_sqm/gross_area*100:.2f}%`）")
        remedies.append("需叠加相邻法定图则（河套 `S/LMCL/2`、牛潭尾 `S/YL-NTM/16` 或米埔 `S/YL-MP/10`）进行跨图则联合预审。")

    for zb in zone_breakdown:
        if zb["is_eco_redline"]:
            hard_clashes.append(f"🔴 **严控生态红线冲突**：侵占 `{zb['clean_zone_name']}` 共 `{zb['overlap_sqm']:,.1f} ㎡`（`{zb['overlap_pct']}%`）")
            if zb["overlap_pct"] < 10.0:
                remedies.append(
                    f"【生态边界微侵占】`{zb['zone_label']}` 推定不准发展：优先按右侧高亮地图退让红线；若无法避让，须评估提交《城规条例》**s.16 规划许可**或 **s.12A 改划申请**。"
                )
            else:
                remedies.append(
                    f"【大面积生态红线冲突】大比例落入 `{zb['zone_label']}`，常规审批极难通过，须调整选址或走 **s.12A 法定改划程序**并配套环评。"
                )

    total_road_sqm = unzoned_road_sqm + mrdj_sqm_total
    if total_road_sqm >= MIN_OVERLAP_SQM:
        if is_infra_project:
            matched_notes.append(f"🟢 **道路/路口基建匹配**：覆盖道路走廊/MRDJ 共 `{total_road_sqm:,.1f} ㎡`（`{total_road_sqm/gross_area*100:.2f}%`），符合交通基建项目定位，不扣减可建面积。")
        else:
            interface_notes.append(
                f"🟠 **公共道路/路口界面重叠（MRDJ + 道路走廊）**：共 `{total_road_sqm:,.1f} ㎡`（`{total_road_sqm/gross_area*100:.2f}%`）。"
            )
            remedies.append(
                "【道路界线/类似代建道路处置】若该部分为项目误划越界，请按高亮图退回红线；若属地契要求发展商代建的公共道路（香港地契 **Green Area 绿色范围**），**须从建筑可建净地（Pink Area）中剥离，不计入地积比**，并对齐运输署/地政总署路界。"
            )

    if nba_sqm >= MIN_OVERLAP_SQM:
        if is_infra_project:
            matched_notes.append(f"ℹ️ **NBA 空间提示**：涉及 `{nba_sqm:,.1f} ㎡`（`{nba_sqm/gross_area*100:.2f}%`）NBA 范围，基建工程须核对具体管线/结构净空与退让要求。")
        else:
            interface_notes.append(f"🟣 **NBA 非建筑用地退让**：压占 `{nba_sqm:,.1f} ㎡`（`{nba_sqm/gross_area*100:.2f}%`），建筑主体须退让（可作绿化/通风/通道）。")
            remedies.append("若因方案限制需微调 NBA 边界，须核对 OZP 备注并评估提交 **s.16 略为放宽（Minor Relaxation）** 申请。")

    heights = sorted({f"{b['bhc_type']}={b['bhc_value']}" for b in bhc_breakdown if b["bhc_type"].upper() != "NBA"})
    if len(heights) > 1:
        interface_notes.append(f"📏 **多档高度管制**：红线横跨 {len(heights)} 个限高梯级（`{', '.join(heights)}`），总平须分梯级控高。")

    non_road_zones = [z["clean_zone_name"] for z in zone_breakdown if (not z["is_eco_redline"]) and (not z["is_mrdj"])]
    if len(non_road_zones) > 1:
        interface_notes.append(f"🧩 **跨多分区混合边界**：同时覆盖 `{len(non_road_zones)}` 类不同用途分区（`{' + '.join(non_road_zones)}`），须按各分区《注释》分别核算兼容用途。")

    if hard_clashes:
        status_level = "error"
        status_label = "存在严控红线冲突（Non-Compliant / Ecological or Boundary Clash）"
    elif interface_notes:
        status_level = "warning"
        status_label = "附条件合规 / 存在界面与设计约束（Conditionally Compliant）"
        if not remedies:
            remedies.append("未触碰生态硬红线；按上述界面/限高约束优化总平即可，落地前同步核对 LandsD 地契及 BD Cap.123 建筑细则。")
    else:
        status_level = "success"
        status_label = "合规（Compliant / Infrastructure Aligned）" if is_infra_project else "合规（Compliant）"
        remedies.append("当前红线在 PlanD（OZP）层面未见边界与生态冲突；落地前核对 LandsD 地契条款及 BD Cap.123/PNAP 细则。")

    return {
        "is_infra_project": is_infra_project,
        "status_level": status_level,
        "status_label": status_label,
        "gross_area_sqm": round(gross_area, 2),
        "gross_area_ha": round(gross_area / 10000.0, 4),
        "net_buildable_sqm": round(net_sqm, 2),
        "net_buildable_ha": round(net_sqm / 10000.0, 4),
        "net_buildable_pct": round(net_sqm / gross_area * 100, 2),
        "sliver_count": len(conflict_layers["sliver_points"]),
        "hard_clashes": hard_clashes,
        "interface_notes": interface_notes,
        "matched_notes": matched_notes,
        "remedies": remedies,
        "zone_breakdown": zone_breakdown,
        "bhc_breakdown": bhc_breakdown,
        "adj_zones": adj_zones,
        "adj_road": adj_road,
        "conflict_layers": conflict_layers,
        "red_geom_2326": red_geom,
    }


def get_zone_color(zl: str, cn: str) -> str:
    zl, cn = (zl or "").upper(), (cn or "").upper()
    if "INNOVATION AND TECHNOLOGY" in cn:
        return "#7B68EE"
    if zl == "MRDJ" or "RAILWAY" in cn or "TRANSPORT" in cn:
        return "#64748B"
    if zl == "GB":
        return "#2E8B57"
    if zl.startswith("CA"):
        return "#14532D"
    if zl in ["O", "OU(A)"]:
        return "#68D391"
    if zl.startswith("R(A)"):
        return "#C56C5C"
    if zl.startswith("V"):
        return "#D69E2E"
    if zl.startswith("G/IC"):
        return "#4299E1"
    return "#A0AEC0"


def add_hk_basemaps(m):
    folium.TileLayer(
        tiles="https://mapapi.geodata.gov.hk/gs/api/v1.0.0/xyz/basemap/wgs84/{z}/{x}/{y}.png",
        attr="Map from Lands Department (HKSAR)",
        name="香港地政总署官方地形图",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
    ).add_to(m)


def create_input_map(data: dict, active_geom_2326=None, enable_draw: bool = True):
    center_4326 = gpd.GeoSeries([data["plan_union"].centroid], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
    if active_geom_2326 is not None:
        c_pt = gpd.GeoSeries([active_geom_2326.centroid], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
        loc, zoom = [c_pt.y, c_pt.x], 15
    else:
        loc, zoom = [center_4326.y, center_4326.x], 14

    m = folium.Map(location=loc, zoom_start=zoom, tiles=None)
    add_hk_basemaps(m)

    folium.GeoJson(
        data["plan_4326"],
        name="S/STT/2 总边界",
        style_function=lambda x: {"color": "#E53E3E", "weight": 2.2, "fillOpacity": 0.0, "dashArray": "6 4"},
    ).add_to(m)

    folium.GeoJson(
        data["zone_4326"],
        name="OZP 法定土地分区",
        style_function=lambda feat: {
            "fillColor": get_zone_color(feat["properties"]["ZONE_LABEL"], feat["properties"]["CLEAN_ZONE_NAME"]),
            "color": "#4A5568",
            "weight": 0.7,
            "fillOpacity": 0.36,
        },
        tooltip=folium.GeoJsonTooltip(fields=["CLEAN_ZONE_NAME", "CALC_AREA_HA"], aliases=["法定分区:", "面积(ha):"]),
    ).add_to(m)

    if not data["bhc_height_4326"].empty:
        folium.GeoJson(
            data["bhc_height_4326"],
            name="BHC 限高梯级",
            show=False,
            style_function=lambda x: {"color": "#008080", "weight": 1.5, "fillColor": "#00CED1", "fillOpacity": 0.1, "dashArray": "3 3"},
            tooltip=folium.GeoJsonTooltip(fields=["BHC_TYPE", "BHC_VALUE"], aliases=["类型:", "限高:"]),
        ).add_to(m)

    if not data["bhc_nba_4326"].empty:
        folium.GeoJson(
            data["bhc_nba_4326"],
            name="⛔ NBA 非建筑用地",
            style_function=lambda x: {"color": "#C53030", "weight": 1.5, "fillColor": "#FC8181", "fillOpacity": 0.4},
            tooltip=folium.GeoJsonTooltip(fields=["BHC_TYPE"], aliases=["管制:"]),
        ).add_to(m)

    if active_geom_2326 is not None:
        gj = to_clean_4326_geojson(active_geom_2326)
        if gj:
            folium.GeoJson(
                gj,
                name="🎯 当前项目红线",
                style_function=lambda x: {"color": "#2563EB", "weight": 3, "fillColor": "#3B82F6", "fillOpacity": 0.15, "dashArray": "5 5"},
            ).add_to(m)

    if enable_draw:
        Draw(
            export=False,
            position="topleft",
            draw_options={
                "polyline": False,
                "circle": False,
                "circlemarker": False,
                "marker": False,
                "rectangle": True,
                "polygon": {
                    "allowIntersection": False,
                    "shapeOptions": {"color": "#2563EB", "weight": 3, "fillOpacity": 0.18},
                },
            },
            edit_options={"edit": True, "remove": True},
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def create_conflict_highlight_map(res: dict, data: dict):
    red_geom = res["red_geom_2326"]
    red_4326 = gpd.GeoSeries([red_geom], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
    minx, miny, maxx, maxy = red_4326.bounds
    center_lat, center_lon = (miny + maxy) / 2, (minx + maxx) / 2

    m = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles=None)
    add_hk_basemaps(m)

    folium.GeoJson(
        data["zone_4326"],
        name="OZP 分区底图",
        style_function=lambda feat: {
            "fillColor": get_zone_color(feat["properties"]["ZONE_LABEL"], feat["properties"]["CLEAN_ZONE_NAME"]),
            "color": "#64748B",
            "weight": 0.6,
            "fillOpacity": 0.22,
        },
        tooltip=folium.GeoJsonTooltip(fields=["CLEAN_ZONE_NAME"], aliases=["底图分区:"]),
    ).add_to(m)

    folium.GeoJson(
        red_4326.__geo_interface__,
        name="🟦 项目总红线 (Outline)",
        style_function=lambda x: {"color": "#1D4ED8", "weight": 3.2, "fillColor": "#60A5FA", "fillOpacity": 0.08, "dashArray": "6 4"},
        tooltip="当前项目总红线",
    ).add_to(m)

    cl = res["conflict_layers"]
    is_infra = res.get("is_infra_project", False)

    for item in cl["out_of_plan"]:
        gj = to_clean_4326_geojson(item["geom"])
        if gj:
            folium.GeoJson(
                gj,
                name="⬛ 超出 S/STT/2 规划边界",
                style_function=lambda x: {"color": "#450A0A", "weight": 3, "fillColor": "#7F1D1D", "fillOpacity": 0.72},
                tooltip=f"🚨 {item['label']}：{item['sqm']:,.2f} ㎡",
            ).add_to(m)

    for item in cl["eco_redline"]:
        gj = to_clean_4326_geojson(item["geom"])
        if gj:
            folium.GeoJson(
                gj,
                name="🟥 生态红线冲突 (GB/CA)",
                style_function=lambda x: {"color": "#991B1B", "weight": 3.5, "fillColor": "#DC2626", "fillOpacity": 0.68},
                tooltip=f"🔴 {item['label']}：侵占 {item['sqm']:,.2f} ㎡",
            ).add_to(m)

    # 道路层：交通基建模式下显示为绿色匹配，常规开发模式下显示为橙色界面提醒
    road_color = "#15803D" if is_infra else "#C2410C"
    road_fill = "#22C55E" if is_infra else "#F97316"
    road_prefix = "🟢 基建匹配" if is_infra else "🟠 界面提醒"
    for item in cl["road_corridor"]:
        gj = to_clean_4326_geojson(item["geom"])
        if gj:
            folium.GeoJson(
                gj,
                name="🟧/🟩 道路/路口走廊",
                style_function=lambda x, rc=road_color, rf=road_fill: {"color": rc, "weight": 2.8, "fillColor": rf, "fillOpacity": 0.55},
                tooltip=f"{road_prefix} {item['label']}：{item['sqm']:,.2f} ㎡",
            ).add_to(m)

    for item in cl["nba_overlap"]:
        gj = to_clean_4326_geojson(item["geom"])
        if gj:
            folium.GeoJson(
                gj,
                name="🟪 NBA 非建筑用地退让区",
                style_function=lambda x: {"color": "#9D174D", "weight": 2.8, "fillColor": "#EC4899", "fillOpacity": 0.58},
                tooltip=f"🟣 {item['label']}：压占 {item['sqm']:,.2f} ㎡",
            ).add_to(m)

    for sp in cl["sliver_points"]:
        pt_4326 = gpd.GeoSeries([sp["pt"]], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
        folium.CircleMarker(
            location=[pt_4326.y, pt_4326.x],
            radius=7,
            color="#B45309",
            weight=2.5,
            fill=True,
            fill_color="#FACC15",
            fill_opacity=0.95,
            tooltip=f"🟡 微碎边噪音位置：{sp['label']}",
        ).add_to(m)

    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(25, 25))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ==================== AI Agent (Tool-Calling) 核心逻辑 ====================
@st.cache_resource
def get_gemini_client_and_model():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not HAS_GENAI or not api_key:
        return None, None
    client = genai.Client(api_key=api_key)
    preferred = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    try:
        listed = [
            m.name.replace("models/", "")
            for m in client.models.list()
            if "gemini" in m.name.lower()
        ]
        for cand in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]:
            if cand in listed and cand not in preferred:
                preferred.insert(0, cand)
    except Exception:
        pass
    return client, preferred


def build_agent_tools(res: dict, data: dict):
    """把确定性空间计算结果与 PDF 条文检索封装为大模型可调用的工具函数"""

    def get_current_redline_spatial_facts() -> str:
        """获取当前已审阅项目红线的精确面积、分区占比、BHC/NBA重叠、外部25米邻接及合规状态。"""
        payload = {
            "project_intent": "交通/道路/市政基建项目" if res.get("is_infra_project") else "常规建设开发项目",
            "status_label": res["status_label"],
            "gross_area_sqm": res["gross_area_sqm"],
            "gross_area_ha": res["gross_area_ha"],
            "net_buildable_sqm": res["net_buildable_sqm"],
            "net_buildable_pct": res["net_buildable_pct"],
            "hard_clashes": res["hard_clashes"],
            "interface_notes": res["interface_notes"],
            "zone_breakdown": [
                {
                    "zone_label": z["zone_label"],
                    "clean_zone_name": z["clean_zone_name"],
                    "overlap_sqm": z["overlap_sqm"],
                    "overlap_pct": z["overlap_pct"],
                    "notes_pages": z["rules"]["notes_pages"],
                    "explanatory_pages": z["rules"]["explanatory_pages"],
                }
                for z in res["zone_breakdown"]
            ],
            "bhc_breakdown": res["bhc_breakdown"],
            "adjacent_zones_25m": res["adj_zones"],
            "adjacent_road_25m": res["adj_road"],
        }
        return json.dumps(payload, ensure_ascii=False)

    def search_ozp_pdf_clauses(query_keyword: str) -> str:
        """按关键词（如 INNOVATION AND TECHNOLOGY、GREEN BELT、RAILWAY、HEIGHT、NBA、REMARKS）检索 s_stt_2_e.pdf 原文与页码。"""
        kw = (query_keyword or "").strip().upper()
        if not kw:
            return "请提供有效英文关键词。"
        hits = []
        for p in data["pdf_pages"]:
            txt = p["text"]
            utxt = txt.upper()
            pos = utxt.find(kw)
            if pos != -1:
                start = max(0, pos - 120)
                excerpt = txt[start:start + 900].replace("\n", " ").strip()
                hits.append({"page": p["page"], "excerpt": excerpt})
                if len(hits) >= 4:
                    break
        if not hits:
            return f"未在 s_stt_2_e.pdf 中直接匹配到关键词 '{query_keyword}'。"
        return json.dumps(hits, ensure_ascii=False)

    return [get_current_redline_spatial_facts, search_ozp_pdf_clauses]


def run_compliance_agent(user_question: str, res: dict, data: dict) -> tuple[str, list[str]]:
    client, models_to_try = get_gemini_client_and_model()
    if client is None:
        return "⚠️ 未检测到可用的 `GEMINI_API_KEY` 或 `google-genai` 库，请先检查本地 `.env` 配置。", []

    tools = build_agent_tools(res, data)
    system_instruction = (
        "你是一位精通香港城市规划制度（Cap. 131《城市规划条例》、OZP 法定图则、s.16/s.12A 程序）"
        "与空间合规审查的 AI Agent。你必须先调用工具获取当前红线的精确空间数据和/或 s_stt_2_e.pdf 原文条款，"
        "再结合问题作答。严禁编造不存在的面积数字或法条页码；若涉及香港地政总署（LandsD 地契/Pink & Green Area）"
        "或屋宇署（BD Cap. 123/PNAP 建筑细节）边界，请明确指出属于哪一层级与后续核查建议。回答请使用清晰中文并保留关键英文规划术语与页码引用。"
    )

    used_tools = []
    last_error = None

    for model_name in models_to_try:
        try:
            chat = client.chats.create(
                model=model_name,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=tools,
                    temperature=0.2,
                ),
            )
            response = chat.send_message(user_question)

            # 自动执行模型发起的 Tool-Calling 循环（最多 4 轮）
            for _ in range(4):
                fn_calls = getattr(response, "function_calls", None) or []
                if not fn_calls:
                    break
                tool_parts = []
                for fc in fn_calls:
                    fname = fc.name
                    fargs = dict(fc.args or {})
                    used_tools.append(f"{fname}({fargs})" if fargs else f"{fname}()")
                    if fname == "get_current_redline_spatial_facts":
                        tool_result = tools[0]()
                    elif fname == "search_ozp_pdf_clauses":
                        tool_result = tools[1](fargs.get("query_keyword", ""))
                    else:
                        tool_result = f"未知工具: {fname}"
                    tool_parts.append(
                        genai_types.Part.from_function_response(
                            name=fname,
                            response={"result": tool_result},
                        )
                    )
                response = chat.send_message(tool_parts)

            answer_text = (getattr(response, "text", None) or "").strip()
            if answer_text:
                return f"*(模型: `{model_name}`)*\n\n{answer_text}", used_tools
        except Exception as e:
            last_error = str(e)
            continue

    return f"❌ Agent 调用失败：{last_error or '未知错误'}", used_tools


# ==================== 主界面 ====================
st.title("🗺️ 香港法定规划（OZP）项目红线实时预审工作台 v3.0")
st.caption("覆盖范围：新田科技城 S/STT/2 | 手绘冲突高亮 + 法定条文页码溯源 + LLM Tool-Calling 规划合规 Agent")

data = load_base_data()
demo_cases = build_realistic_demo_cases(data)

with st.sidebar:
    st.header("🎛️ 审查参数配置")
    project_intent = st.selectbox(
        "1. 拟建项目类型（决定道路/界面研判口径）：",
        [
            "常规建设开发项目（创科/住宅/公建）",
            "交通/道路/市政基建项目（放行MRDJ与道路）",
        ],
    )
    mode = st.radio(
        "2. 红线输入方式：",
        [
            "✍️ 地图手绘任意红线（实时动态预审）",
            "📂 真实轮廓示范案例（不规则/微侵占）",
            "⬆️ 上传自定义红线文件（.geojson）",
        ],
    )
    st.markdown("---")
    st.markdown(
        "**🎨 高亮透视图图例说明：**\n"
        "- 🟦 **蓝色虚线**：你的项目总红线\n"
        "- 🟥 **深红高亮**：严控生态红线冲突（GB / CA）\n"
        "- 🟧 **亮橙高亮**：常规模式下道路/路口界面\n"
        "- 🟩 **绿色高亮**：基建模式下匹配的道路/路口\n"
        "- 🟪 **玫红高亮**：NBA 非建筑用地退让区\n"
        "- 🟡 **黄色圆点**：被过滤的 `<0.5㎡` 微碎边位置"
    )
    st.markdown("---")
    st.caption(
        "架构边界说明：当前聚焦香港规划署（PlanD）OZP 法定图则层；"
        "二/三期可扩展接入地政总署（LandsD）地契/现状地段边界，以及屋宇署（BD）Cap.123 / PNAP 建筑细则。"
    )

col_map, col_report = st.columns([1.08, 1.17], gap="large")

target_geom_2326 = None
active_title = ""

if mode == "📂 真实轮廓示范案例（不规则/微侵占）":
    chosen = st.sidebar.selectbox("选择预设示范案例：", list(demo_cases.keys()))
    target_geom_2326 = demo_cases[chosen]
    active_title = chosen
    with col_map:
        st.subheader("📍 全局区位底图（示范案例）")
        m = create_input_map(data, active_geom_2326=target_geom_2326, enable_draw=False)
        st_folium(m, width=None, height=600, key=f"demo_{chosen}", returned_objects=[])

elif mode == "⬆️ 上传自定义红线文件（.geojson）":
    uploaded = st.sidebar.file_uploader("上传项目红线 GeoJSON 文件", type=["geojson", "json"])
    if uploaded is not None:
        raw_gj = json.load(uploaded)
        gdf_up = gpd.GeoDataFrame.from_features(raw_gj["features"] if "features" in raw_gj else [raw_gj])
        if gdf_up.crs is None:
            minx = gdf_up.total_bounds[0]
            gdf_up = gdf_up.set_crs(epsg=4326 if abs(minx) <= 180 else 2326)
        target_geom_2326 = safe_union(gdf_up.to_crs(epsg=2326).geometry)
        active_title = f"上传项目：{uploaded.name}"
    with col_map:
        st.subheader("📍 全局区位底图（自定义文件）")
        m = create_input_map(data, active_geom_2326=target_geom_2326, enable_draw=False)
        st_folium(m, width=None, height=600, key="upload_map", returned_objects=[])

else:
    with col_map:
        h1, h2 = st.columns([3, 1.4])
        h1.subheader("✍️ 步骤 1：手绘项目红线")
        if h2.button("🗑️ 一键清空画布", width="stretch"):
            st.session_state["draw_reset_id"] += 1
            st.rerun()

        st.caption("提示：点左上角【五边形画笔】勾勒闭环；如需重画，直接点上方【一键清空画布】即可。")
        m = create_input_map(data, active_geom_2326=None, enable_draw=True)
        map_out = st_folium(
            m,
            width=None,
            height=560,
            key=f"draw_map_{st.session_state['draw_reset_id']}",
            returned_objects=["all_drawings", "last_active_drawing"],
        )

        drawings = (map_out or {}).get("all_drawings") or []
        valid_drawings = [d for d in drawings if d and d.get("geometry", {}).get("type") in ["Polygon", "MultiPolygon"]]
        if valid_drawings:
            if len(valid_drawings) > 1:
                pick_idx = st.selectbox(
                    f"画布当前共有 {len(valid_drawings)} 个多边形，请选择要审阅的范围：",
                    options=list(range(len(valid_drawings))),
                    index=len(valid_drawings) - 1,
                    format_func=lambda i: f"第 {i + 1} 个绘制的多边形" + ("（最新）" if i == len(valid_drawings) - 1 else ""),
                )
            else:
                pick_idx = 0
            geom_4326 = shape(valid_drawings[pick_idx]["geometry"])
            target_geom_2326 = gpd.GeoSeries([geom_4326], crs="EPSG:4326").to_crs(epsg=2326).iloc[0]
            active_title = f"手绘范围 #{pick_idx + 1}（{project_intent.split('（')[0]}）"

with col_report:
    st.subheader("🔍 步骤 2：冲突精准高亮与合规研判")
    if target_geom_2326 is None:
        st.info("👈 请在左侧地图点击【五边形画笔】勾勒一个闭合红线（或切换到左侧示范案例）。")
    else:
        res = run_realtime_audit(target_geom_2326, data, project_intent)
        if "error" in res:
            st.error(res["error"])
        else:
            audit_key = f"{active_title}|{res['gross_area_sqm']}|{project_intent}"
            if st.session_state["last_audited_key"] != audit_key:
                st.session_state["last_audited_key"] = audit_key
                st.session_state["agent_history"] = []

            if res["status_level"] == "success":
                st.success(f"**预审结论：{res['status_label']}**")
            elif res["status_level"] == "warning":
                st.warning(f"**预审结论：{res['status_label']}**")
            else:
                st.error(f"**预审结论：{res['status_label']}**")

            k1, k2, k3 = st.columns(3)
            k1.metric("红线总面积", f"{res['gross_area_ha']:.2f} ha", f"{res['gross_area_sqm']:,.0f} ㎡")
            k2.metric("有效可建净面积", f"{res['net_buildable_ha']:.2f} ha", f"占比 {res['net_buildable_pct']}%")
            k3.metric("已定位微碎边", f"{res['sliver_count']} 处", "见下方黄点标记")

            st.markdown("#### 🎯 冲突与压占空间精准高亮透视图")
            hm = create_conflict_highlight_map(res, data)
            st_folium(hm, width=None, height=320, key=f"hl_{audit_key}", returned_objects=[])

            if res["hard_clashes"]:
                st.markdown("#### 🚨 严控红线冲突（需退让或走法定改划）")
                for c in res["hard_clashes"]:
                    st.markdown(f"- {c}")

            if res["interface_notes"]:
                st.markdown("#### 🟠 界面剥离与总平设计约束")
                for n in res["interface_notes"]:
                    st.markdown(f"- {n}")

            if res.get("matched_notes"):
                for mn in res["matched_notes"]:
                    st.markdown(f"- {mn}")

            st.markdown("#### ⚖️ 香港法定处置与审批路径建议")
            for r in res["remedies"]:
                st.markdown(f"- {r}")

            st.markdown("#### 📑 命中的法定分区（OZP）与条文页码")
            if res["zone_breakdown"]:
                df_z = pd.DataFrame([
                    {
                        "法定分区": z["clean_zone_name"],
                        "面积(㎡)": z["overlap_sqm"],
                        "占比(%)": z["overlap_pct"],
                        "《注释》页码": ", ".join(map(str, z["rules"]["notes_pages"])) or "见 Covering Notes",
                        "《说明书》页码": ", ".join(map(str, z["rules"]["explanatory_pages"])) or "-",
                    }
                    for z in res["zone_breakdown"]
                ])
                st.dataframe(df_z, width="stretch", hide_index=True)

                with st.expander("📖 展开查看精准法定条文原文摘录（s_stt_2_e.pdf）", expanded=False):
                    for z in res["zone_breakdown"]:
                        st.markdown(f"**{z['clean_zone_name']}**")
                        for sn in z["rules"]["snippets"]:
                            st.caption(f"[s_stt_2_e.pdf 第 {sn['page']} 页] {sn['excerpt']}...")

            st.markdown("#### 🏗️ 高度管制（BHC）与非建筑用地（NBA）明细")
            if res["bhc_breakdown"]:
                df_b = pd.DataFrame([
                    {
                        "管制类型": b["bhc_type"],
                        "限值/规则": b["bhc_value"],
                        "覆盖面积(㎡)": b["overlap_sqm"],
                        "占比(%)": b["overlap_pct"],
                    }
                    for b in res["bhc_breakdown"]
                ])
                st.dataframe(df_b, width="stretch", hide_index=True)
            else:
                st.caption("该红线范围内未检出 BHC 高度或 NBA 叠加记录。")

            # ==================== 步骤 3：LLM Tool-Calling 规划合规 Agent ====================
            st.markdown("---")
            st.subheader("🤖 步骤 3：AI 规划合规 Agent（Tool-Calling 实证问答）")
            st.caption("选择“快捷模板”或“自定义提问”（二选一，互不干扰）；Agent 会调用空间工具与法定图则条款作答。")

            q_mode = st.radio(
                "提问方式：",
                ["使用快捷提问模板", "自定义输入问题"],
                horizontal=True,
                key=f"q_mode_{audit_key}",
            )

            templates = [
                "结合当前红线的分区、面积、BHC限高/NBA及条文页码，给出核心合规审查要点与下一步审批建议。",
                "如果在此红线内拟建100米高研发/办公建筑并配套商业或人才公寓，哪些用途可能属于Column 1或Column 2（需s.16申请）？高度与NBA有何限制？",
                "请总结当前红线外围25米邻接界面与道路/边界情况，指出哪些属于PlanD规划层，哪些需进一步核对LandsD地契或BD建筑细则。",
            ]

            if q_mode == "使用快捷提问模板":
                st.selectbox(
                    "快捷提问模板：",
                    templates,
                    key=f"tpl_select_{audit_key}",
                )
                st.text_input(
                    "自定义问题输入框（当前已停用，切回“自定义输入问题”即可编辑）：",
                    value="",
                    disabled=True,
                    key=f"custom_q_disabled_{audit_key}",
                )
                final_question = st.session_state[f"tpl_select_{audit_key}"]
            else:
                st.selectbox(
                    "快捷提问模板（已冻结停用）：",
                    templates,
                    disabled=True,
                    key=f"tpl_disabled_{audit_key}",
                )
                final_question = st.text_area(
                    "请输入你的自定义规划/合规问题（建议 300 字以内）：",
                    value="",
                    height=90,
                    placeholder="例如：如果黄色圆点或边界微侵占区域希望推进建设，需要怎么走流程和手续？属于PlanD还是LandsD？",
                    key=f"custom_q_active_{audit_key}",
                )

            if st.button("🚀 让 Agent 调用工具并生成研判", type="primary", key=f"run_agent_{audit_key}"):
                q_clean = (final_question or "").strip()
                if not q_clean:
                    st.warning("请先填写自定义问题后再点击生成。")
                else:
                    with st.spinner("Agent 正在调用空间工具与检索法定图则条款..."):
                        ans, tools_used = run_compliance_agent(q_clean, res, data)
                        st.session_state["agent_history"] = [{
                            "q": q_clean,
                            "a": ans,
                            "tools": tools_used,
                        }]

            if st.session_state["agent_history"]:
                latest = st.session_state["agent_history"][-1]
                st.markdown(f"**🙋 提问：** {latest['q']}")
                if latest["tools"]:
                    st.caption(f"🛠️ 已调用工具：`{'` → `'.join(latest['tools'])}`")
                st.markdown(latest["a"])
           