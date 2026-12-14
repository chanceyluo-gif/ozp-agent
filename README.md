# HK OZP Redline Compliance Agent (S/STT/2)
**香港法定分区计划大纲图（OZP）项目红线空间审计与法规合规 Agent**

An interactive spatial compliance auditing prototype and Tool-Calling AI Agent built for Hong Kong Outline Zoning Plans (demonstrated on **San Tin Technopole `S/STT/2`**). It bridges deterministic GIS geometry intersection (GeoPandas/Shapely), statutory PDF clause retrieval, and LLM reasoning to catch redline clashes early while explicitly delineating institutional boundaries across Hong Kong's three-tier development control system (**PlanD → LandsD → BD**).

---

## 1. Core Capabilities / 核心功能

- **Interactive Redline Input (`app_interactive_auditor.py`)**:
  - Freehand polygon drawing directly on Hong Kong Lands Department (LandsD) & OpenStreetMap basemaps via Leaflet.Draw.
  - Upload external `.geojson` site boundaries or inspect realistic irregular/micro-encroachment benchmark cases.
- **Deterministic Spatial Engine (`EPSG:2326` HK1980 Grid)**:
  - **Intent-Aware Net Buildable Area Calculation**: Distinguishes general building developments (deducting road corridors/`MRDJ` and Non-Building Areas/`NBA` via geometric union) from transport/infrastructure projects.
  - **Micro-Sliver Filtering (`< 0.5 m²`)**: Filters digitization boundary noise to prevent false positives while pinning yellow circle markers at exact coordinates for human review.
  - **25m Adjacency Ring Scan**: Automatically identifies surrounding statutory zones and adjacent road corridors.
- **Visual Conflict Highlighting**:
  - Color-coded spatial overlay isolating ecological redline encroachments (`GB` / `CA`), road/junction interfaces (`MRDJ`), `NBA` setback zones, and stepped Building Height Control (`BHC`) bands.
- **Tool-Calling Statutory Q&A Agent (`google-genai`)**:
  - Equips the LLM with deterministic tools (`get_current_redline_spatial_facts` and `search_ozp_pdf_clauses`) to ground responses in exact computed areas and `s_stt_2_e.pdf` page citations rather than parametric guessing.

---

## 2. Three-Tier Institutional Scope / 香港三层审批架构边界

To avoid domain hallucinations, this prototype explicitly scopes its statutory coverage:
1. **Current Focus — Planning Department (`PlanD` / Cap. 131 OZP)**: Zoning compatibility (`Column 1` vs. `Column 2`), `BHC` height bands, `NBA` constraints, and statutory pathways (`s.16` Planning Permission, `Minor Relaxation`, `s.12A` Rezoning).
2. **Extensible Layer 2 — Lands Department (`LandsD`)**: Land lease conditions, `Pink Area` vs. `Green Area` responsibilities, lot boundary encroachment, and lease modification / premium assessment.
3. **Extensible Layer 3 — Buildings Department (`BD` / Cap. 123 & PNAP)**: Detailed building bulk, site coverage, prescribed window lighting/ventilation, and AP exemptions.

---

## 3. Repository Structure / 仓库结构

```text
ozp-agent/
├── app_interactive_auditor.py   # Main Streamlit + Folium + Tool-Calling Agent workbench (v3.0)
├── step1_clean_and_audit.py     # Esri JSON / GeoJSON ingestion, CRS standardization (EPSG:2326), text cleaning
├── step2_spatial_engine.py      # Spatial overlay & net area calculation engine
├── step3_extract_pdf_rules.py   # Statutory Notes & Explanatory Statement PDF indexing
├── step4_compliance_agent.py    # CLI Tool-Calling prototype
├── step5_redline_auditor.py     # Batch redline auditing & standalone HTML map/Markdown report generator
├── make_sliver_test_file.py     # Synthetic <0.5 m² digitization sliver test generator
├── run_10q_benchmark.py         # 10-question comparative evaluation (Baseline vs. Spatial+PDF Agent)
├── input_redlines/              # Sample & custom project redline GeoJSON files
├── output/                      # Cleaned layers, audit reports, and benchmark comparison records
├── .env.example                 # Environment variable template (API key excluded via .gitignore)
└── requirements.txt             # Python dependencies

## 4. Evaluation Summary / 对比评测摘要
Using a 10-question benchmark (output/benchmark_10q_comparison.md) covering parcel geometry, BHC/NBA deductions, statutory page citations, and cross-departmental boundaries:

Baseline (Parametric LLM without tools/evidence) frequently misestimated specific parcel areas (e.g., approximating a 151.7 ha Green Belt parcel as ~126 ha or misstating height limits) and guessed generic page ranges.

Spatial + PDF Agent anchored numerical answers to exact EPSG:2326 geometry computations, cited verified s_stt_2_e.pdf page numbers, and explicitly flagged out-of-scope queries belonging to LandsD lease terms or BD building regulations.

## 5. # 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 4. Launch the interactive workbench
streamlit run app_interactive_auditor.py
