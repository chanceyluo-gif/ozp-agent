import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
from google import genai
from google.genai import types as genai_types

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
load_dotenv(dotenv_path=BASE_DIR / ".env")

MIN_OVERLAP_SQM = 0.5


def safe_union(geom_series):
    valid = geom_series.buffer(0)
    if hasattr(valid, "union_all"):
        return valid.union_all()
    return valid.unary_union


def load_env_and_data():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("❌ 未在 .env 中找到 GEMINI_API_KEY")

    gdf_plan = gpd.read_file(OUTPUT_DIR / "sst2_plan_clean_2326.geojson").to_crs(epsg=2326)
    gdf_zone = gpd.read_file(OUTPUT_DIR / "sst2_zone_clean_2326.geojson").to_crs(epsg=2326)
    gdf_bhc = gpd.read_file(OUTPUT_DIR / "sst2_bhc_clean_2326.geojson").to_crs(epsg=2326)
    gdf_plan["geometry"] = gdf_plan.geometry.buffer(0)
    gdf_zone["geometry"] = gdf_zone.geometry.buffer(0)
    gdf_bhc["geometry"] = gdf_bhc.geometry.buffer(0)

    with open(OUTPUT_DIR / "sst2_pdf_pages.json", "r", encoding="utf-8") as f:
        pdf_pages = json.load(f)

    client = genai.Client(api_key=api_key)
    preferred = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]
    active_model = None
    for m in preferred:
        try:
            client.models.generate_content(model=m, contents="ping")
            active_model = m
            break
        except Exception:
            continue
    if not active_model:
        raise RuntimeError("❌ 未找到可用 Gemini 模型，请检查 API 配额或网络。")

    return client, active_model, gdf_plan, gdf_zone, gdf_bhc, pdf_pages


def compute_parcel_facts(parcel_idx: int, gdf_plan, gdf_zone, gdf_bhc) -> dict:
    row = gdf_zone.iloc[parcel_idx]
    geom = row.geometry
    area_sqm = float(geom.area)
    zl = str(row["ZONE_LABEL"])
    zc = str(row["CLEAN_ZONE_NAME"])

    overlaps = []
    nba_sqm = 0.0
    for _, b_row in gdf_bhc[gdf_bhc.intersects(geom)].iterrows():
        inter_a = float(geom.intersection(b_row.geometry).area)
        if inter_a >= MIN_OVERLAP_SQM:
            bt = str(b_row.get("BHC_TYPE", ""))
            bv = str(b_row.get("BHC_VALUE", ""))
            if bt.upper() == "NBA":
                nba_sqm += inter_a
            overlaps.append({
                "bhc_type": bt,
                "bhc_value": bv,
                "overlap_sqm": round(inter_a, 2),
                "overlap_pct": round(inter_a / area_sqm * 100, 2),
            })
    overlaps.sort(key=lambda x: x["overlap_sqm"], reverse=True)

    return {
        "parcel_index": int(parcel_idx),
        "zone_label": zl,
        "clean_zone_name": zc,
        "area_sqm": round(area_sqm, 2),
        "area_ha": round(area_sqm / 10000.0, 4),
        "nba_overlap_sqm": round(nba_sqm, 2),
        "net_after_nba_sqm": round(max(0.0, area_sqm - nba_sqm), 2),
        "bhc_nba_overlaps": overlaps,
    }


def search_pdf_keyword(kw: str, pdf_pages: list) -> list:
    u_kw = kw.upper()
    hits = []
    for p in pdf_pages:
        txt = p["text"]
        pos = txt.upper().find(u_kw)
        if pos != -1:
            start = max(0, pos - 100)
            hits.append({
                "page": p["page"],
                "excerpt": txt[start:start + 750].replace("\n", " ").strip(),
            })
            if len(hits) >= 3:
                break
    return hits


def build_10_questions(gdf_plan, gdf_zone, gdf_bhc, pdf_pages):
    # 挑出代表性地块：最大创科地块(#9)、交通总站地块(#119)、最大GB地块(#122)
    it_idx = int(gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("INNOVATION AND TECHNOLOGY", case=False, na=False)].geometry.area.idxmax())
    tr_idx = int(gdf_zone[gdf_zone["CLEAN_ZONE_NAME"].str.contains("RAILWAY TERMINUS", case=False, na=False)].geometry.area.idxmax())
    gb_idx = int(gdf_zone[gdf_zone["ZONE_LABEL"].str.upper() == "GB"].geometry.area.idxmax())

    f_it = compute_parcel_facts(it_idx, gdf_plan, gdf_zone, gdf_bhc)
    f_tr = compute_parcel_facts(tr_idx, gdf_plan, gdf_zone, gdf_bhc)
    f_gb = compute_parcel_facts(gb_idx, gdf_plan, gdf_zone, gdf_bhc)

    return [
        {
            "id": "Q01",
            "category": "空间面积与限高/NBA精算",
            "question": f"在新田科技城 OZP (S/STT/2) 中，面积最大的创科用地（地块 #{it_idx}）总面积是多少公顷/平方米？它叠加了哪些 BHC 高度管制和 NBA 非建筑用地，扣除 NBA 后面积是多少？",
            "ground_truth_hint": f"地块 #{it_idx} 总面积 {f_it['area_ha']} ha ({f_it['area_sqm']} ㎡)，NBA 重叠 {f_it['nba_overlap_sqm']} ㎡，扣除后 {f_it['net_after_nba_sqm']} ㎡，含多档 BHCB。",
            "evidence_pack": {"parcel_facts": f_it},
        },
        {
            "id": "Q02",
            "category": "创科分区法条与页码溯源",
            "question": "新田科技城 OZP (S/STT/2) 的 'Other Specified Uses' 标注为 'Innovation and Technology' 时，其规划意向与用途表主要出现在 s_stt_2_e.pdf 的哪些页码？有何核心要求？",
            "ground_truth_hint": "主要出现在第 18、19 页（及第 34、56 页等相关页），聚焦创科研发、生产、数据中心、人才公寓等及用途栏规定。",
            "evidence_pack": {"pdf_hits": search_pdf_keyword("INNOVATION AND TECHNOLOGY", pdf_pages)},
        },
        {
            "id": "Q03",
            "category": "交通枢纽空间约束核查",
            "question": f"新田科技城 OZP (S/STT/2) 中最大的铁路及公共运输总站用地（地块 #{tr_idx}，OU RAILWAY TERMINUS AND PUBLIC TRANSPORT TERMINUS）面积多大？在 BHC 图层中是否存在高度或 NBA 重叠？",
            "ground_truth_hint": f"地块 #{tr_idx} 面积 {f_tr['area_ha']} ha ({f_tr['area_sqm']} ㎡)，当前 BHC 图层无重叠记录（0 项）。",
            "evidence_pack": {"parcel_facts": f_tr, "pdf_hits": search_pdf_keyword("RAILWAY TERMINUS", pdf_pages)},
        },
        {
            "id": "Q04",
            "category": "绿化地带 (GB) 规划原则与审批路径",
            "question": f"在新田科技城 OZP (S/STT/2) 中，面积最大的绿化地带（地块 #{gb_idx}，GB）约多少公顷？若拟建项目轻微侵占 GB 边缘，香港法定规划框架下一般推定是什么？需评估哪些法定程序？",
            "ground_truth_hint": f"GB 地块 #{gb_idx} 约 {f_gb['area_ha']} ha；GB 一般推定不准发展，涉及改划或突破法定限制需评估 s.12A 或 s.16 程序并退让。",
            "evidence_pack": {"parcel_facts": f_gb, "pdf_hits": search_pdf_keyword("GREEN BELT", pdf_pages)},
        },
        {
            "id": "Q05",
            "category": "Column 1 与 Column 2 用途制度",
            "question": "在香港法定分区计划大纲图（OZP）《注释》中，Column 1 用途和 Column 2 用途的审批门槛有何本质区别？",
            "ground_truth_hint": "Column 1 为经常准许用途（符合法定图则及附带条件即可）；Column 2 为须向城规会（TPB）按《城规条例》第 16 条（s.16）申请规划许可的用途。",
            "evidence_pack": {"pdf_hits": search_pdf_keyword("COLUMN 1", pdf_pages)},
        },
        {
            "id": "Q06",
            "category": "s.16 与 s.12A 法定路径区分",
            "question": "当拟建项目方案与现行 OZP 存在冲突时，香港《城市规划条例》（Cap. 131）下的第 16 条（s.16）申请与第 12A 条（s.12A）申请分别适用于什么情形？",
            "ground_truth_hint": "s.16 适用于图则内 Column 2 用途申请或略为放宽限制（不改变分区主性质）；s.12A 适用于申请修订/修改法定 OZP 图则或改划土地用途。",
            "evidence_pack": {"pdf_hits": search_pdf_keyword("TOWN PLANNING BOARD", pdf_pages)},
        },
        {
            "id": "Q07",
            "category": "BHC 高度数值专业解读",
            "question": "在解读 OZP 图则中的 BHC 建筑物高度管制数值（如 15、35、75、100、125）时，规划师不能简单把它等同于“从地面起算的绝对层高”，为什么？",
            "ground_truth_hint": "香港高度管制常涉及主水平基准（mPD）或特定高度定义与豁免条款，需结合图则 Notes/Remarks 及屋宇署（BD）高度计算规则核对。",
            "evidence_pack": {"parcel_facts": f_it, "pdf_hits": search_pdf_keyword("HEIGHT", pdf_pages)},
        },
        {
            "id": "Q08",
            "category": "NBA 非建筑用地设计约束",
            "question": "当项目红线压占非建筑用地（NBA）时，总平设计上通常如何处置？若需调整 NBA 范围，涉及哪类法定/规划核查？",
            "ground_truth_hint": "建筑主体一般需退让 NBA（作绿化、通风、景观或通道等）；调整需核查 OZP 注释/备注及城规会 s.16/放宽条款。",
            "evidence_pack": {"parcel_facts": f_it, "pdf_hits": search_pdf_keyword("NON-BUILDING", pdf_pages)},
        },
        {
            "id": "Q09",
            "category": "PlanD 与 LandsD 权责边界",
            "question": "如果项目红线超出了代建公共道路的一半，或侵占了相邻同性质地段，这属于规划署（PlanD）OZP 还是地政总署（LandsD）的管辖范畴？",
            "ground_truth_hint": "属于地政总署（LandsD）地段界线/业权与地契条款（如 Pink Area / Green Area、Lease Modification、补地价）范畴，而非单纯 OZP 分区用途问题。",
            "evidence_pack": {"parcel_facts": f_it},
        },
        {
            "id": "Q10",
            "category": "PlanD 与 BD 建筑细则边界",
            "question": "建筑内部的层高、订明窗户采光通风、出挑/露台尺寸以及楼宇间距等细则，主要归香港哪个部门及哪类法规规管？当前 OZP 图则是否直接规定这些细节？",
            "ground_truth_hint": "主要归屋宇署（BD）依《建筑物条例》（Cap. 123）、《建筑物（规划）规例》及认可人士作业备考（PNAP）规管；OZP 宏观图则通常不直接规定这些建筑细则。",
            "evidence_pack": {"pdf_hits": search_pdf_keyword("BUILDING", pdf_pages)},
        },
    ]


def _call_with_retry(client, model_name: str, contents, config, retries: int = 4) -> str:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return (getattr(resp, "text", None) or "").strip()
        except Exception as e:
            last_err = e
            if attempt < retries:
                wait_sec = 2 * attempt
                print(f"   ↻ 接口临时波动（第 {attempt}/{retries} 次），{wait_sec} 秒后重试...")
                time.sleep(wait_sec)
            else:
                raise last_err


def ask_baseline(client, model_name: str, question: str) -> str:
    return _call_with_retry(
        client=client,
        model_name=model_name,
        contents=f"请简洁直接回答以下香港城市规划与合规审查问题（控制在 180 字以内）：\n{question}",
        config=genai_types.GenerateContentConfig(temperature=0.2),
    )


def ask_agent_with_evidence(client, model_name: str, q_item: dict) -> str:
    ev_text = json.dumps(q_item["evidence_pack"], ensure_ascii=False)
    prompt = (
        "你是香港法定规划合规审查 Agent。请严格依据下方提供的【空间与 PDF 检索证据包】作答（控制在 200 字以内），"
        "准确引用具体数字和 PDF 页码；若证据包未涵盖某细节，请明确指出：\n"
        f"【证据包】\n{ev_text}\n\n"
        f"【问题】\n{q_item['question']}"
    )
    return _call_with_retry(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=genai_types.GenerateContentConfig(temperature=0.2),
    )


def main():
    print("🚀 开始运行 10 道黄金对比评测（Baseline 纯模型直答 vs. Spatial+PDF Agent）...\n")
    client, model_name, gdf_plan, gdf_zone, gdf_bhc, pdf_pages = load_env_and_data()
    print(f"✅ 使用模型：{model_name}\n")

    questions = build_10_questions(gdf_plan, gdf_zone, gdf_bhc, pdf_pages)
    results = []

    for idx, item in enumerate(questions, 1):
        print(f"[{idx}/10] 正在评测 {item['id']}（{item['category']}）...")
        base_ans = ask_baseline(client, model_name, item["question"])
        time.sleep(1.5)  # 礼貌控速，避免免费层触发每分钟请求数限制
        agent_ans = ask_agent_with_evidence(client, model_name, item)
        time.sleep(1.5)

        results.append({
            **item,
            "baseline_answer": base_ans,
            "agent_answer": agent_ans,
        })
        print(f"   ✓ {item['id']} 完成")

    json_out = OUTPUT_DIR / "benchmark_10q_comparison.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            [{k: v for k, v in r.items() if k != "evidence_pack"} for r in results],
            f,
            ensure_ascii=False,
            indent=2,
        )

    md_lines = [
        "# 10 道黄金对比评测记录：Baseline（纯模型直答）vs. Spatial + PDF Agent",
        "",
        f"- **评测模型**：`{model_name}`",
        "- **评测目的**：验证在加入新田科技城 `S/STT/2` 空间计算事实与法定图则文本检索后，模型在精确地块指标、法条页码引用及部门边界划界上的表现差异。",
        "",
    ]
    for r in results:
        md_lines.extend([
            f"## {r['id']}｜{r['category']}",
            f"- **问题**：{r['question']}",
            f"- **核对参考要点**：{r['ground_truth_hint']}",
            "",
            "**A. Baseline（无空间/文档证据直答）**",
            f"> {r['baseline_answer']}",
            "",
            "**B. Spatial + PDF Agent（带空间事实与 PDF 检索证据）**",
            f"> {r['agent_answer']}",
            "",
            "---",
        ])

    md_out = OUTPUT_DIR / "benchmark_10q_comparison.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"✅ 10 题对比评测全部完成！")
    print(f"   - Markdown 对比详表：{md_out}")
    print(f"   - JSON 结构化记录：{json_out}")
    print("=" * 68)


if __name__ == "__main__":
    main()