import json
import re
from pathlib import Path
import geopandas as gpd
import pandas as pd
import folium
from shapely.geometry import box
from shapely.ops import nearest_points, unary_union

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
INPUT_REDLINE_DIR = BASE_DIR / "input_redlines"
REPORTS_DIR = OUTPUT_DIR / "audit_reports"

INPUT_REDLINE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 过滤 1 平方米以下的数字化微碎边角误差（解决此前出现的 0.0 ㎡ 噪音问题）
MIN_OVERLAP_SQM = 1.0
ADJACENCY_BUFFER_M = 25.0


def safe_union_gdf(gdf: gpd.GeoDataFrame):
    """兼容不同版本 GeoPandas 的几何合并函数"""
    valid_geoms = gdf.geometry.buffer(0)
    if hasattr(valid_geoms, "union_all"):
        return valid_geoms.union_all()
    return valid_geoms.unary_union


def load_base_layers():
    plan_path = OUTPUT_DIR / "sst2_plan_clean_2326.geojson"
    zone_path = OUTPUT_DIR / "sst2_zone_clean_2326.geojson"
    bhc_path = OUTPUT_DIR / "sst2_bhc_clean_2326.geojson"
    pdf_path = OUTPUT_DIR / "sst2_pdf_pages.json"

    for p in [plan_path, zone_path, bhc_path, pdf_path]:
        if not p.exists():
            raise FileNotFoundError(f"❌ 缺少前置基础文件 {p}，请先确保 step1 和 step3 已运行。")

    gdf_plan = gpd.read_file(plan_path).to_crs(epsg=2326)
    gdf_zone = gpd.read_file(zone_path).to_crs(epsg=2326)
    gdf_bhc = gpd.read_file(bhc_path).to_crs(epsg=2326)

    # 修复潜在几何自相交问题，防止空间叠加报错
    gdf_plan["geometry"] = gdf_plan.geometry.buffer(0)
    gdf_zone["geometry"] = gdf_zone.geometry.buffer(0)
    gdf_bhc["geometry"] = gdf_bhc.geometry.buffer(0)

    with open(pdf_path, "r", encoding="utf-8") as f:
        pdf_pages = json.load(f)

    return gdf_plan, gdf_zone, gdf_bhc, pdf_pages


def ensure_demo_redlines(gdf_plan, gdf_zone, gdf_bhc):
    """如果 input_redlines 为空，自动生成 3 个贴近实务的模拟项目红线 GeoJSON"""
    existing = list(INPUT_REDLINE_DIR.glob("*.geojson")) + list(INPUT_REDLINE_DIR.glob("*.shp"))
    if existing:
        return

    print("🛠️  检测到 input_redlines 为空，正在自动生成 3 个真实场景模拟项目红线...\n")
    plan_union = safe_union_gdf(gdf_plan)

    it_gdf = gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False)]
    gb_gdf = gdf_zone[gdf_zone["ZONE_LABEL"].str.upper() == "GB"]
    tr_gdf = gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("RAILWAY|TRANSPORT", case=False, na=False)]
    nba_gdf = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() == "NBA"]

    # 案例 1：创科研发地块（跨多档限高 + 压到 NBA 非建筑用地）
    nba_union = safe_union_gdf(nba_gdf) if not nba_gdf.empty else None
    case1_geom = None
    if not it_gdf.empty and nba_union is not None:
        for _, row in it_gdf.assign(a=it_gdf.geometry.area).sort_values("a", ascending=False).iterrows():
            ov = row.geometry.intersection(nba_union)
            if not ov.is_empty and ov.area > 500:
                pt_nba = ov.representative_point()
                pt_it = row.geometry.representative_point()
                cx = pt_nba.x * 0.7 + pt_it.x * 0.3
                cy = pt_nba.y * 0.7 + pt_it.y * 0.3
                case1_geom = box(cx - 140, cy - 110, cx + 140, cy + 110).intersection(plan_union)
                break
    if case1_geom is None and not it_gdf.empty:
        pt = it_gdf.iloc[0].geometry.representative_point()
        case1_geom = box(pt.x - 120, pt.y - 100, pt.x + 120, pt.y + 100).intersection(plan_union)

    # 案例 2：带病报批红线（同时跨创科区、绿化地带 GB 及道路预留走廊）
    case2_geom = None
    if not it_gdf.empty and not gb_gdf.empty:
        it_union = safe_union_gdf(it_gdf)
        gb_union = safe_union_gdf(gb_gdf)
        p1, p2 = nearest_points(it_union, gb_union)
        # 如果创科与 GB 距离过远，退而求其次找任意开发用地与 GB 的最近点
        if p1.distance(p2) > 260:
            dev_gdf = gdf_zone[gdf_zone["ZONE_LABEL"].str.upper().isin(["OU", "R(A)1", "R(A)2", "G/IC"])]
            p1, p2 = nearest_points(safe_union_gdf(dev_gdf), gb_union)
        minx, maxx = min(p1.x, p2.x) - 65, max(p1.x, p2.x) + 65
        miny, maxy = min(p1.y, p2.y) - 65, max(p1.y, p2.y) + 65
        case2_geom = box(minx, miny, maxx, maxy).intersection(plan_union)

    # 案例 3：纯净合规的交通枢纽毗邻用地
    case3_geom = None
    if not tr_gdf.empty:
        best_tr = tr_gdf.assign(a=tr_gdf.geometry.area).sort_values("a", ascending=False).iloc[0].geometry
        pt = best_tr.representative_point()
        inner = best_tr.buffer(-2) if not best_tr.buffer(-2).is_empty else best_tr
        case3_geom = box(pt.x - 75, pt.y - 60, pt.x + 75, pt.y + 60).intersection(inner)

    demos = [
        ("case1_it_nba_multi_bhc", "拟建创科研发中心（跨限高+压NBA）", case1_geom),
        ("case2_clash_it_gb_road", "带病报批方案（误跨GB绿化带+道路）", case2_geom),
        ("case3_transport_clean", "交通枢纽配套项目（纯净合规样本）", case3_geom),
    ]

    for fname, label, geom in demos:
        if geom is not None and not geom.is_empty:
            out_gdf = gpd.GeoDataFrame(
                [{"project_id": fname, "project_name": label}],
                geometry=[geom],
                crs="EPSG:2326",
            )
            out_gdf.to_file(INPUT_REDLINE_DIR / f"{fname}.geojson", driver="GeoJSON")


def lookup_statutory_rules(zone_label: str, clean_zone_name: str, pdf_pages: list) -> dict:
    """精准检索法定《注释》(Notes) 与《说明书》(ES) 页码，自动避开目录页"""
    u_name = clean_zone_name.upper()
    terms = []
    if "INNOVATION AND TECHNOLOGY" in u_name:
        terms.append("INNOVATION AND TECHNOLOGY")
    elif "RAILWAY" in u_name or "TRANSPORT" in u_name:
        terms.extend(["RAILWAY TERMINUS", "RAILWAY", "PUBLIC TRANSPORT"])
    elif zone_label.upper() == "GB":
        terms.append("GREEN BELT")
    elif zone_label.upper().startswith("CA"):
        terms.append("CONSERVATION AREA")
    elif zone_label.upper().startswith("R(A)"):
        terms.append("RESIDENTIAL (GROUP A)")
    elif zone_label.upper().startswith("G/IC"):
        terms.append("GOVERNMENT, INSTITUTION OR COMMUNITY")
    elif zone_label.upper() == "O":
        terms.append("OPEN SPACE")
    elif zone_label.upper().startswith("V"):
        terms.append("VILLAGE TYPE DEVELOPMENT")
    else:
        # 提取括号内的特定用途名称
        m = re.search(r"\((.+)\)", u_name)
        terms.append(m.group(1).strip() if m else zone_label.upper())

    notes_pages = []
    es_pages = []
    snippets = []

    for p in pdf_pages:
        pnum = p["page"]
        txt = p["text"]
        utxt = txt.upper()

        if not any(t in utxt for t in terms):
            continue

        # 排除典型目录页（同时含多个大类标题+页码列表，不含 Column 1 / Planning Intention）
        is_toc = ("SCHEDULE OF USES" in utxt and "PAGE" in utxt and "COLUMN 1" not in utxt and pnum <= 10)
        if is_toc:
            continue

        is_notes_body = (pnum <= 45) and ("COLUMN 1" in utxt or "PLANNING INTENTION" in utxt or "REMARKS" in utxt)
        if is_notes_body:
            notes_pages.append(pnum)
            if len(snippets) < 2:
                # 优先截取 Planning Intention 或 Remarks 段落
                anchor = utxt.find("PLANNING INTENTION")
                if anchor == -1:
                    anchor = utxt.find("REMARKS")
                if anchor == -1:
                    anchor = utxt.find(terms[0])
                start = max(0, anchor - 60) if anchor != -1 else 0
                snippet_txt = txt[start:start + 420].replace("\n", " ").strip()
                snippets.append({"page": pnum, "excerpt": snippet_txt})
        elif pnum > 45:
            es_pages.append(pnum)

    return {
        "search_terms": terms,
        "notes_pages": notes_pages,
        "explanatory_pages": es_pages[:8],
        "snippets": snippets,
    }


def audit_single_redline(redline_path: Path, gdf_plan, gdf_zone, gdf_bhc, pdf_pages) -> dict:
    gdf_red = gpd.read_file(redline_path)
    if gdf_red.crs is None:
        gdf_red = gdf_red.set_crs(epsg=2326)
    else:
        gdf_red = gdf_red.to_crs(epsg=2326)

    red_geom = safe_union_gdf(gdf_red)
    gross_area = float(red_geom.area)
    proj_name = (
        str(gdf_red["project_name"].iloc[0])
        if "project_name" in gdf_red.columns
        else redline_path.stem
    )

    plan_union = safe_union_gdf(gdf_plan)
    zone_union = safe_union_gdf(gdf_zone)

    # 1. 越界与未单列道路走廊核查
    out_of_plan_geom = red_geom.difference(plan_union)
    out_of_plan_sqm = float(out_of_plan_geom.area) if not out_of_plan_geom.is_empty else 0.0

    in_plan_geom = red_geom.intersection(plan_union)
    unzoned_road_geom = in_plan_geom.difference(zone_union)
    unzoned_road_sqm = float(unzoned_road_geom.area) if not unzoned_road_geom.is_empty else 0.0

    # 2. 内部法定土地用途 (OZP ZONE) 叠加拆解
    zone_hits = []
    sliver_filtered = 0
    exclusion_geoms = []  # 用于精确去重计算“不可常规建设面积”

    if out_of_plan_sqm >= MIN_OVERLAP_SQM:
        exclusion_geoms.append(out_of_plan_geom)
    if unzoned_road_sqm >= MIN_OVERLAP_SQM:
        exclusion_geoms.append(unzoned_road_geom)

    for idx, row in gdf_zone[gdf_zone.intersects(red_geom)].iterrows():
        inter = red_geom.intersection(row.geometry)
        area_sqm = float(inter.area)
        if area_sqm < MIN_OVERLAP_SQM:
            if area_sqm > 0:
                sliver_filtered += 1
            continue

        z_label = str(row["ZONE_LABEL"])
        z_clean = str(row["CLEAN_ZONE_NAME"])
        is_eco_redline = z_label.upper() in ["GB", "CA", "CA(1)"]
        if is_eco_redline:
            exclusion_geoms.append(inter)

        zone_hits.append({
            "zone_row_id": int(idx),
            "zone_label": z_label,
            "clean_zone_name": z_clean,
            "overlap_sqm": round(area_sqm, 2),
            "overlap_pct": round(area_sqm / gross_area * 100, 2),
            "is_eco_redline": is_eco_redline,
        })

    # 按分区名汇总合并（避免同类型多块地分散显示）
    zone_summary = {}
    for zh in zone_hits:
        key = (zh["zone_label"], zh["clean_zone_name"], zh["is_eco_redline"])
        zone_summary[key] = zone_summary.get(key, 0.0) + zh["overlap_sqm"]

    zone_breakdown = []
    for (zl, zc, eco), sqm in sorted(zone_summary.items(), key=lambda x: x[1], reverse=True):
        rules = lookup_statutory_rules(zl, zc, pdf_pages)
        zone_breakdown.append({
            "zone_label": zl,
            "clean_zone_name": zc,
            "overlap_sqm": round(sqm, 2),
            "overlap_pct": round(sqm / gross_area * 100, 2),
            "is_eco_redline": eco,
            "rules": rules,
        })

    # 3. 内部 BHC 高度与 NBA 非建筑用地拆解
    bhc_breakdown = []
    nba_sqm_total = 0.0
    for idx, row in gdf_bhc[gdf_bhc.intersects(red_geom)].iterrows():
        inter = red_geom.intersection(row.geometry)
        area_sqm = float(inter.area)
        if area_sqm < MIN_OVERLAP_SQM:
            if area_sqm > 0:
                sliver_filtered += 1
            continue

        b_type = str(row.get("BHC_TYPE", ""))
        b_val = str(row.get("BHC_VALUE", ""))
        if b_type.upper() == "NBA":
            nba_sqm_total += area_sqm
            exclusion_geoms.append(inter)

        bhc_breakdown.append({
            "bhc_type": b_type,
            "bhc_value": b_val,
            "overlap_sqm": round(area_sqm, 2),
            "overlap_pct": round(area_sqm / gross_area * 100, 2),
        })
    bhc_breakdown.sort(key=lambda x: x["overlap_sqm"], reverse=True)

    # 4. 严格几何去重计算“有效可建净面积 (Net Potentially Buildable Area)”
    if exclusion_geoms:
        excl_union = unary_union(exclusion_geoms)
        excl_area_sqm = float(excl_union.area)
    else:
        excl_area_sqm = 0.0
    net_buildable_sqm = max(0.0, gross_area - excl_area_sqm)

    # 5. 外部 25 米邻接界面扫描（看红线外围紧挨着什么分区与道路）
    ring_geom = red_geom.buffer(ADJACENCY_BUFFER_M).difference(red_geom)
    adj_zones = set()
    for _, row in gdf_zone[gdf_zone.intersects(ring_geom)].iterrows():
        if ring_geom.intersection(row.geometry).area >= MIN_OVERLAP_SQM:
            adj_zones.add(str(row["CLEAN_ZONE_NAME"]))
    touches_road = ring_geom.intersection(plan_union).difference(zone_union).area >= 10.0

    # 6. 自动生成风险等级与合规结论摘要
    clashes = []
    if out_of_plan_sqm >= MIN_OVERLAP_SQM:
        clashes.append(f"🚨 红线超出 S/STT/2 规划区外边界 {out_of_plan_sqm:,.1f} ㎡")
    if unzoned_road_sqm >= MIN_OVERLAP_SQM:
        clashes.append(f"🛣️ 红线侵占未单列分区的道路预留走廊 {unzoned_road_sqm:,.1f} ㎡ ({unzoned_road_sqm/gross_area*100:.1f}%)")
    for zb in zone_breakdown:
        if zb["is_eco_redline"]:
            clashes.append(f"🌲 触碰生态管制红线 {zb['clean_zone_name']}：{zb['overlap_sqm']:,.1f} ㎡ ({zb['overlap_pct']}%)")
    if nba_sqm_total >= MIN_OVERLAP_SQM:
        clashes.append(f"⛔ 压占非建筑用地 (NBA)：{nba_sqm_total:,.1f} ㎡ ({nba_sqm_total/gross_area*100:.1f}%)，建楼须退让")

    height_vals = sorted({f"{b['bhc_type']}={b['bhc_value']}" for b in bhc_breakdown if b["bhc_type"].upper() != "NBA"})
    if len(height_vals) > 1:
        clashes.append(f"📐 红线横跨 {len(height_vals)} 个不同高度管制区 ({', '.join(height_vals)})，总平排布须分梯级控高")

    if not clashes:
        verdict = "✅ 初步合规（未检出越界、道路侵占、生态红线或 NBA 冲突）"
    elif any("🚨" in c or "🌲" in c or "🛣️" in c for c in clashes):
        verdict = "🔴 高风险冲突（存在生态红线/道路走廊/越界侵占，建议调整项目红线）"
    else:
        verdict = "🟠 附条件合规（存在 NBA 退让或多档限高约束，须在总平设计中响应）"

    return {
        "project_id": redline_path.stem,
        "project_name": proj_name,
        "source_file": str(redline_path.relative_to(BASE_DIR)),
        "verdict": verdict,
        "gross_area_sqm": round(gross_area, 2),
        "gross_area_ha": round(gross_area / 10000.0, 4),
        "net_buildable_sqm": round(net_buildable_sqm, 2),
        "net_buildable_pct": round(net_buildable_sqm / gross_area * 100, 2),
        "out_of_plan_sqm": round(out_of_plan_sqm, 2),
        "unzoned_road_sqm": round(unzoned_road_sqm, 2),
        "nba_overlap_sqm": round(nba_sqm_total, 2),
        "sliver_filtered_count": sliver_filtered,
        "clashes": clashes,
        "zone_breakdown": zone_breakdown,
        "bhc_breakdown": bhc_breakdown,
        "adjacent_zones_25m": sorted(list(adj_zones)),
        "adjacent_road_corridor": touches_road,
        "geometry_2326": red_geom,
    }


def write_markdown_report(res: dict):
    md_path = REPORTS_DIR / f"{res['project_id']}_audit_report.md"
    lines = [
        f"# 项目红线法定规划预审报告：{res['project_name']}",
        "",
        f"- **项目文件**：`{res['source_file']}`",
        f"- **综合预审结论**：**{res['verdict']}**",
        f"- **项目红线总面积（Gross Area）**：`{res['gross_area_sqm']:,.2f} ㎡`（`{res['gross_area_ha']} ha`）",
        f"- **扣除红线冲突及 NBA 后的有效可建净面积（Net Buildable）**：`{res['net_buildable_sqm']:,.2f} ㎡`（占总面积 **`{res['net_buildable_pct']}%`**）",
        f"- **数据清洗提示**：本次叠加已自动过滤 `{res['sliver_filtered_count']}` 处小于 `{MIN_OVERLAP_SQM} ㎡` 的数字化微碎边角噪音。",
        "",
        "## 一、 核心红线冲突与设计约束提示",
    ]
    if res["clashes"]:
        for c in res["clashes"]:
            lines.append(f"- {c}")
    else:
        lines.append("- 未发现硬性红线冲突或 NBA 退让压占。")

    lines.extend([
        "",
        "## 二、 红线内部法定用途分区（OZP ZONE）及法条页码溯源",
        "| 法定分区 | 占用面积 (㎡) | 占比 (%) | 生态红线警示 | 《注释》法定正文页码 | 《说明书》参考页码 |",
        "| :--- | ---: | ---: | :---: | :--- | :--- |",
    ])
    for zb in res["zone_breakdown"]:
        eco = "⚠️ 是" if zb["is_eco_redline"] else "否"
        npages = ", ".join(map(str, zb["rules"]["notes_pages"])) or "需人工复核"
        epages = ", ".join(map(str, zb["rules"]["explanatory_pages"])) or "-"
        lines.append(f"| {zb['clean_zone_name']} | {zb['overlap_sqm']:,.2f} | {zb['overlap_pct']}% | {eco} | 第 {npages} 页 | 第 {epages} 页 |")

    if res["unzoned_road_sqm"] >= MIN_OVERLAP_SQM:
        lines.append(f"| *未单列分区（主要为道路走廊）* | {res['unzoned_road_sqm']:,.2f} | {res['unzoned_road_sqm']/res['gross_area_sqm']*100:.2f}% | 🛣️ 道路冲突 | 见 Covering Notes | - |")

    lines.extend(["", "### 相关法定条款原文摘录（精准页码溯源）"])
    for zb in res["zone_breakdown"]:
        lines.append(f"**{zb['clean_zone_name']}**")
        if zb["rules"]["snippets"]:
            for sn in zb["rules"]["snippets"]:
                lines.append(f"> **[s_stt_2_e.pdf 第 {sn['page']} 页]**：{sn['excerpt']}...")
        else:
            lines.append("> *(该分区未命中标准规划意向模板，请直接查阅上述页码原文)*")
        lines.append("")

    lines.extend([
        "## 三、 建筑物高度（BHC）与非建筑用地（NBA）切分明细",
        "| 管制类型 | 限值/规则 | 覆盖面积 (㎡) | 占红线比例 (%) |",
        "| :--- | :--- | ---: | ---: |",
    ])
    if res["bhc_breakdown"]:
        for b in res["bhc_breakdown"]:
            lines.append(f"| {b['bhc_type']} | {b['bhc_value']} | {b['overlap_sqm']:,.2f} | {b['overlap_pct']}% |")
    else:
        lines.append("| 无 BHC/NBA 叠加 | - | 0.00 | 0.00% |")

    lines.extend([
        "",
        f"## 四、 外部界面邻接扫描（红线外延 {int(ADJACENCY_BUFFER_M)} 米缓冲环）",
        f"- **是否紧邻道路预留走廊**：{'✅ 是（需重点核查道路退线及车行出入口条件）' if res['adjacent_road_corridor'] else '否'}",
        f"- **外围 {int(ADJACENCY_BUFFER_M)} 米内相邻法定分区**：{', '.join(res['adjacent_zones_25m']) if res['adjacent_zones_25m'] else '无'}",
        "",
        "---",
        "*说明：本报告聚焦香港规划署（PlanD）OZP 法定规划层预审；实际项目落地仍需进一步叠加地政总署（LandsD）地契/现状地段边界，以及屋宇署（BD）《建筑物条例》/ PNAP 关于层高、采光开窗与楼宇间距之细则。*",
    ])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def get_zone_color(zone_label: str, clean_name: str) -> str:
    zl = (zone_label or "").upper()
    cn = (clean_name or "").upper()
    if "INNOVATION AND TECHNOLOGY" in cn:
        return "#7B68EE"  # 创科：蓝紫色
    if "RAILWAY" in cn or "TRANSPORT" in cn:
        return "#4A5568"  # 交通：深岩灰
    if zl == "GB":
        return "#2E8B57"  # 绿化地带：深森绿
    if zl.startswith("CA"):
        return "#14532D"  # 自然保育：墨绿
    if zl == "O":
        return "#68D391"  # 休憩用地：亮草绿
    if zl.startswith("R(A)"):
        return "#C56C5C"  # 住宅：砖红
    if zl.startswith("V"):
        return "#D69E2E"  # 乡村：土黄
    if zl.startswith("G/IC"):
        return "#4299E1"  # 政府/社区：天蓝
    return "#A0AEC0"      # 其他：浅灰


def build_interactive_map(gdf_plan, gdf_zone, gdf_bhc, audit_results: list):
    """生成浏览器双击即可打开的交互式冲突审图 HTML"""
    # 在 HK1980 投影坐标系算完中心点再转 WGS84，避免经纬度质心偏差警告
    center_2326 = gpd.GeoSeries([safe_union_gdf(gdf_plan).centroid], crs="EPSG:2326")
    center_4326 = center_2326.to_crs(epsg=4326).iloc[0]

    m = folium.Map(location=[center_4326.y, center_4326.x], zoom_start=14, tiles="CartoDB positron")

    # 1. 规划区总红线
    plan_4326 = gdf_plan[["geometry"]].to_crs(epsg=4326)
    folium.GeoJson(
        plan_4326,
        name="S/STT/2 法定规划区总边界",
        style_function=lambda x: {"color": "#E53E3E", "weight": 2.5, "fillOpacity": 0.0, "dashArray": "6 4"},
    ).add_to(m)

    # 2. OZP 土地用途分区底图
    zone_vis = gdf_zone[["ZONE_LABEL", "CLEAN_ZONE_NAME", "CALC_AREA_HA", "geometry"]].copy().to_crs(epsg=4326)
    zone_vis["CALC_AREA_HA"] = zone_vis["CALC_AREA_HA"].round(2)
    folium.GeoJson(
        zone_vis,
        name="OZP 法定土地用途分区 (ZONE)",
        style_function=lambda feat: {
            "fillColor": get_zone_color(feat["properties"]["ZONE_LABEL"], feat["properties"]["CLEAN_ZONE_NAME"]),
            "color": "#555555",
            "weight": 0.7,
            "fillOpacity": 0.42,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["CLEAN_ZONE_NAME", "CALC_AREA_HA"],
            aliases=["法定分区:", "地块面积(公顷):"],
        ),
    ).add_to(m)

    # 3. BHC 高度管制层（非 NBA）
    bhc_height = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() != "NBA"][["BHC_TYPE", "BHC_VALUE", "geometry"]].copy().to_crs(epsg=4326)
    if not bhc_height.empty:
        folium.GeoJson(
            bhc_height,
            name="BHC 建筑物高度管制梯级",
            show=False,  # 默认先收起，可在右上角随时勾选打开
            style_function=lambda x: {"color": "#008080", "weight": 1.6, "fillColor": "#00CED1", "fillOpacity": 0.12, "dashArray": "3 3"},
            tooltip=folium.GeoJsonTooltip(fields=["BHC_TYPE", "BHC_VALUE"], aliases=["高度类型:", "限高数值:"]),
        ).add_to(m)

    # 4. NBA 非建筑用地警示层
    bhc_nba = gdf_bhc[gdf_bhc["BHC_TYPE"].str.upper() == "NBA"][["BHC_TYPE", "BHC_VALUE", "geometry"]].copy().to_crs(epsg=4326)
    if not bhc_nba.empty:
        folium.GeoJson(
            bhc_nba,
            name="⛔ NBA 非建筑用地/走廊 (重点避让)",
            style_function=lambda x: {"color": "#C53030", "weight": 1.8, "fillColor": "#FC8181", "fillOpacity": 0.48},
            tooltip=folium.GeoJsonTooltip(fields=["BHC_TYPE"], aliases=["管制类型:"]),
        ).add_to(m)

    # 5. 待审计的项目红线（每个项目一个醒目图层 + 点击弹出完整审计卡）
    fg_projects = folium.FeatureGroup(name="🎯 待审计项目红线 (点击查看预审结论)")
    for res in audit_results:
        geom_4326 = gpd.GeoSeries([res["geometry_2326"]], crs="EPSG:2326").to_crs(epsg=4326).iloc[0]
        clashes_html = "<br>".join(res["clashes"]) if res["clashes"] else "无硬性红线冲突"
        zones_html = "<br>".join(
            [f"· {z['clean_zone_name']}: {z['overlap_pct']}% (Notes p.{','.join(map(str, z['rules']['notes_pages'])) or '-'})"
             for z in res["zone_breakdown"]]
        )
        popup_html = f"""
        <div style="width:320px; font-family: sans-serif; font-size: 12.5px; line-height: 1.5;">
            <h4 style="margin:0 0 6px 0; color:#1A202C;">{res['project_name']}</h4>
            <b>结论：</b>{res['verdict']}<br>
            <b>总面积：</b>{res['gross_area_sqm']:,.0f} ㎡ ({res['gross_area_ha']} ha)<br>
            <b>净可建面积：</b><span style="color:#2B6CB0;font-weight:bold;">{res['net_buildable_sqm']:,.0f} ㎡ ({res['net_buildable_pct']}%)</span><br>
            <hr style="margin:6px 0;">
            <b>冲突与约束：</b><br>{clashes_html}<br>
            <hr style="margin:6px 0;">
            <b>命中的分区与法条页码：</b><br>{zones_html}
        </div>
        """
        border_color = "#FF0055" if "高风险" in res["verdict"] else ("#FF8C00" if "附条件" in res["verdict"] else "#00B894")
        folium.GeoJson(
            geom_4326.__geo_interface__,
            style_function=lambda x, bc=border_color: {"color": bc, "weight": 3.5, "fillColor": bc, "fillOpacity": 0.22},
            popup=folium.Popup(popup_html, max_width=350),
            tooltip=f"点击查看预审报告：{res['project_name']}",
        ).add_to(fg_projects)

    fg_projects.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    map_path = OUTPUT_DIR / "redline_audit_map.html"
    m.save(str(map_path))
    return map_path


def main():
    print("🚀 启动香港 OZP 项目红线自动审计引擎 (v1.0)...\n")
    gdf_plan, gdf_zone, gdf_bhc, pdf_pages = load_base_layers()
    ensure_demo_redlines(gdf_plan, gdf_zone, gdf_bhc)

    redline_files = sorted(list(INPUT_REDLINE_DIR.glob("*.geojson")) + list(INPUT_REDLINE_DIR.glob("*.shp")))
    print(f"📂 在 input_redlines 中发现 {len(redline_files)} 个待审计项目红线：\n")

    all_results = []
    json_export = []

    for rf in redline_files:
        res = audit_single_redline(rf, gdf_plan, gdf_zone, gdf_bhc, pdf_pages)
        md_path = write_markdown_report(res)
        all_results.append(res)

        export_item = {k: v for k, v in res.items() if k != "geometry_2326"}
        json_export.append(export_item)

        print("=" * 72)
        print(f"📌 项目：{res['project_name']} ({rf.name})")
        print(f"   结论：{res['verdict']}")
        print(f"   面积：总面积 {res['gross_area_sqm']:,.1f} ㎡ | 去重后有效可建净面积 {res['net_buildable_sqm']:,.1f} ㎡ ({res['net_buildable_pct']}%)")
        if res["clashes"]:
            for c in res["clashes"]:
                print(f"   - {c}")
        print(f"   📝 详细预审报告已生成：{md_path.relative_to(BASE_DIR)}")

    summary_json = OUTPUT_DIR / "redline_audit_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(json_export, f, ensure_ascii=False, indent=2)

    map_path = build_interactive_map(gdf_plan, gdf_zone, gdf_bhc, all_results)
    print("\n" + "=" * 72)
    print(f"🗺️  交互式冲突审图网页已生成：{map_path}")
    print("👉 请在 Windows 文件夹中双击打开 output\\redline_audit_map.html 查看可视化效果！")


if __name__ == "__main__":
    main()