"""
Generate Kitchen AI Coursework Report (.docx) — CN7050 Intelligent Systems
Matches the structure/style of friend reports (ResolveDesk / Adaptive Trademark Intelligence)
Run: python generate_final_report.py
Output: Kitchen_AI_Coursework_Report.docx
"""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

PROJECT_ROOT = r"D:\foodwaste-agentic"
IMG_DIR = os.path.join(PROJECT_ROOT, "report_images")
OUTPUT = os.path.join(PROJECT_ROOT, "Kitchen_AI_Coursework_Report.docx")

NAVY = RGBColor(0x1F, 0x4E, 0x79)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GRAY = RGBColor(0x55, 0x55, 0x55)

doc = Document()

# ---- Base styles ----
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)


def set_cell_bg(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    tcPr.append(shd)


def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = NAVY if level == 1 else BLUE
    return h


def add_para(text, bold=False, italic=False, size=11, align=None, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_caption(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = GRAY
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    return p


def add_image(photo_file, caption_text, width=5.8):
    path = os.path.join(IMG_DIR, photo_file)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(caption_text)
    else:
        p = doc.add_paragraph()
        run = p.add_run(f"[INSERT SCREENSHOT: {photo_file}]")
        run.bold = True
        run.font.color.rgb = RGBColor(0xC0, 0, 0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(caption_text)


def add_table(headers, rows, header_bg="1F4E79", font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, htext in enumerate(headers):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(htext)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(hdr[i], header_bg)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(val))
            run.font.size = Pt(font_size)
    doc.add_paragraph()
    return table


# =====================================================================
# TITLE PAGE
# =====================================================================
doc.add_paragraph("\n" * 2)
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Kitchen AI")
run.bold = True
run.font.size = Pt(26)
run.font.color.rgb = NAVY

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub.add_run("Food Waste Reduction for Cafeterias Using a Multi-Agent Workflow")
run.font.size = Pt(16)
run.font.color.rgb = BLUE

doc.add_paragraph("\n" * 1)
info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info.add_run("SCHOOL OF ARCHITECTURE, COMPUTING & ENGINEERING\n")
run.font.size = Pt(12)
run.bold = True
run2 = info.add_run("Department of Computer Science and Digital Technologies (CDT)\n\n")
run2.font.size = Pt(12)
run3 = info.add_run("Coursework Report\nTerm A: 2026–27\n")
run3.font.size = Pt(12)
run4 = info.add_run("Module: Intelligent Systems\nModule Code: CN7050\n\n")
run4.font.size = Pt(12)
run5 = info.add_run("Submission date: 16 December 2026\nLab Tutor: Afroza Rahman")
run5.font.size = Pt(12)

doc.add_page_break()

# =====================================================================
# TABLE OF CONTENTS (manual)
# =====================================================================
add_heading("Table of Contents", level=1)
toc_items = [
    ("Section 1 — Application and Workflow Selection", "5"),
    ("1.1  Introduction & Motivation", "5"),
    ("1.2  Explanation of the Workflow and Diagram", "5"),
    ("1.3  Objectives", "6"),
    ("Section 2 — Selection of AI Technologies", "7"),
    ("2.1  Identification of Similar Systems", "7"),
    ("2.2  Innovative Approach", "7"),
    ("2.3  AI Methods and Tools Chosen", "7"),
    ("Section 3 — Simulations & Development Setup", "9"),
    ("3.1  Simulation Environments and Setup Parameters", "9"),
    ("3.2  Agent-Wise Task Distribution, Functionality, and Datasets", "9"),
    ("3.3  Encoding and Data Processing", "10"),
    ("Section 4 — Use Case Explanation with Evidence", "13"),
    ("4.1  Step-by-Step Workflow Execution", "13"),
    ("4.2  Developed User Interface and External Interaction", "16"),
    ("Section 5 — Conclusions & References", "18"),
    ("5.1  Conclusions, Social, Legal and Ethical Issues", "18"),
    ("5.2  References", "19"),
]
for text, page in toc_items:
    p = doc.add_paragraph()
    run = p.add_run(text + "\t" + page)
    run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(2)

doc.add_page_break()

# =====================================================================
# LIST OF FIGURES
# =====================================================================
add_heading("List of Figures", level=1)
add_table(
    ["Figure", "Description", "Page"],
    [
        ["Figure 1", "Kitchen AI workflow — agents and data flow", "5"],
        ["Figure 2", "Today tab — AI metrics and high-risk escalations", "13"],
        ["Figure 3", "Prep plan — AI vs manager quantities per dish", "13"],
        ["Figure 4", "Supplier orders — ingredients, costs and approvals", "14"],
        ["Figure 5", "Customers tab — flash deals and pre-orders", "15"],
        ["Figure 6", "Insights tab — weekly report and decision log", "16"],
        ["Figure 7", "Ask AI tab — grounded chat interface", "16"],
    ],
)

# =====================================================================
# LIST OF TABLES
# =====================================================================
add_heading("List of Tables", level=1)
add_table(
    ["Table", "Description", "Page"],
    [
        ["Table 1", "Project targets and recorded outcomes", "6"],
        ["Table 2", "AI methods and tools", "7"],
        ["Table 3", "Agent tasks, inputs and outputs", "9"],
        ["Table 4", "Dataset sources and uses", "9"],
        ["Table 5", "Evaluation results — forecast confidence and waste logged", "11"],
    ],
)

doc.add_page_break()

# =====================================================================
# SECTION 1
# =====================================================================
add_heading("Section 1 — Application and Workflow Selection", level=1)

add_heading("1.1 Introduction & Motivation", level=2)
add_para(
    "Cafeterias operate on tight margins and face daily uncertainty in customer demand. "
    "Overproduction leads to significant food waste, increased costs, and unnecessary busywork "
    "for kitchen staff who must manually track waste, reconcile inventory, and decide what to do "
    "with leftovers. A cafeteria preparing 300 portions daily might waste 20–30 portions "
    "(£60–£90) each day. Over a month, that is £1,800–£2,700 in wasted food plus staff time spent "
    "on manual logging."
)
add_para(
    "Problem: Without an intelligent system, cafeterias react to waste after it happens rather "
    "than preventing it. Managers spend time on low-risk decisions that AI could handle "
    "automatically."
)
add_para(
    "Motivation: The Kitchen AI system addresses this by autonomously forecasting demand, "
    "generating prep plans, reconciling waste from real sales data, and escalating only "
    "high-risk decisions to the manager — less waste, lower cost, zero busywork."
)

add_heading("1.2 Explanation of the Workflow and Diagram", level=2)
add_para("Figure 1. Kitchen AI workflow")
add_image("ss_07_workflow.png", "Figure 1. Kitchen AI workflow — agents and data flow", width=6.0)
add_para(
    "Agent coordination: Each agent has a specific task and passes its results to the next stage. "
    "DataAgent establishes what happened by cleaning and validating raw sales data. "
    "DemandPredictor forecasts per-dish demand. KitchenAgent generates prep lists, supplier "
    "orders, and waste alerts. Autopilot orchestrates plan → reconcile → decide automatically. "
    "Human review keeps the decision to authorise high-risk actions with a manager."
)

add_heading("1.3 Objectives", level=2)
add_table(
    ["Objective", "Project target", "Recorded outcome"],
    [
        ["Demand forecasting",
         "Forecast daily covers per dish with backtested confidence",
         "Backtested confidence score displayed per run (High / Moderate / Low)"],
        ["Autonomous planning",
         "AI generates prep plan and supplier orders without manual input",
         "Autopilot runs plan() and reconcile() automatically on page load"],
        ["High-risk control",
         "100% of high-risk actions routed to manager for approval",
         "High-risk escalations shown with Approve / Reject buttons"],
        ["Waste reduction",
         "Auto-reconcile prepared vs. sold from real sales data",
         "Waste logged in data/processed/kitchen.db with reasons"],
        ["Demand-side waste reduction",
         "Move surplus food via flash deals and pre-orders",
         "Customers tab shows flash deals and 'I'm coming' pre-order buttons"],
        ["Usable UI",
         "Manager-facing dashboard with clear tabs",
         "Today, Customers, Insights, Ask AI tabs implemented"],
    ],
)

doc.add_page_break()

# =====================================================================
# SECTION 2
# =====================================================================
add_heading("Section 2 — Selection of AI Technologies", level=1)

add_heading("2.1 Identification of Similar Systems", level=2)
add_para(
    "Existing cafeteria waste systems typically provide dashboards that show waste after it "
    "happens, requiring manual logging and manual replanning. They do not autonomously generate "
    "prep plans or reconcile waste against actual sales. Brynjolfsson, Li and Raymond (2025) "
    "studied a support assistant that suggested replies to staff; in Kitchen AI, staff can check "
    "the proposed prep quantities and edit them before accepting. Yao et al. (2025) checked "
    "database changes in τ-bench; similarly, Kitchen AI verifies stored results after approval — "
    "the queued prep plan, the saved order and the decision log entry."
)

add_heading("2.2 Innovative Approach", level=2)
add_para(
    "Relative to typical cafeteria management tools, this project contributes four things:"
)
add_para("1. Autonomous daily cycle — autopilot.py runs plan → reconcile → decide without human clicks; only high-risk actions wait for manager approval.", bold=False)
add_para("2. Demand-side waste reduction — The Customers tab moves surplus food via flash deals and pre-orders before it is wasted.", bold=False)
add_para("3. Real-data reconciliation — Waste is reconciled against actual sales from cafeteria_sales.csv, not simulated data.", bold=False)
add_para("4. Transparency — Every decision is logged with reason, tier, and approver in the decision log.", bold=False)

add_heading("2.3 AI Methods and Tools Chosen", level=2)
add_table(
    ["Category", "Choice", "Why it was used"],
    [
        ["Programming", "Python", "Same environment fits the model, runs the agents and supports repeatable checks."],
        ["Forecasting", "DemandPredictor (same-weekday mean + XGBoost)", "models/best_model.joblib pre-trained on real sales data; DemandPredictor.predict() available."],
        ["Kitchen logic", "KitchenAgent", "Generates prep lists, supplier orders, inventory, alerts, donation/discount proposals."],
        ["Orchestration", "Autopilot", "Coordinates plan → reconcile → decide; SQLite audit trail."],
        ["Interface", "Streamlit", "Browser-based dashboard; st.data_editor, st.chat_input, tabs."],
        ["LLM", "Ollama / OpenAI / Anthropic / mock", "agents/llm_client.py — Ask AI chat with grounded context."],
        ["Storage", "SQLite + CSV", "data/processed/kitchen.db for decisions; cafeteria_sales.csv for sales."],
        ["Configuration", "YAML", "config.yaml — menu items, suppliers, autonomy thresholds, LLM settings."],
    ],
)

doc.add_page_break()

# =====================================================================
# SECTION 3
# =====================================================================
add_heading("Section 3 — Simulations & Development Setup", level=1)

add_heading("3.1 Simulation Environments and Setup Parameters", level=2)
add_para(
    "The local run used Python 3.14, scikit-learn, XGBoost, Streamlit 1.28+, PyYAML and Joblib. "
    "For a fresh setup, open PowerShell in the project folder:"
)
add_para("cd D:\\foodwaste-agentic", italic=True)
add_para("python -m venv .venv", italic=True)
add_para(".venv\\Scripts\\Activate.ps1", italic=True)
add_para("pip install -r requirements.txt", italic=True)
add_para("streamlit run app.py", italic=True)

add_heading("3.2 Agent-Wise Task Distribution, Functionality, and Datasets", level=2)
add_table(
    ["Agent or stage", "Function", "Dataset or input", "Output"],
    [
        ["DataAgent", "Clean and validate sales data", "Raw CSV rows (cafeteria_sales.csv)", "Cleaned DataFrame"],
        ["DemandPredictor", "Forecast demand per menu item", "Historical sales (last 4 weeks same-weekday)", "Forecast DataFrame, confidence score"],
        ["KitchenAgent", "Prep lists, supplier orders, inventory, alerts", "Forecast, recipes, stock", "Prep list, order list, waste proposals"],
        ["Autopilot", "Orchestrate plan → reconcile → decide", "Config, sales data", "Approved actions, escalations"],
    ],
)

add_table(
    ["Dataset or source", "Processing and justification", "Use"],
    [
        ["cafeteria_sales.csv", "8,768 rows, 2022-01-01 to 2024-12-31", "Training, forecasting, reconciliation"],
        ["config.yaml", "Menu items, suppliers, costs, thresholds", "System configuration"],
        ["models/best_model.joblib", "Pre-trained XGBoost/RandomForest", "Demand prediction"],
        ["kitchen.db", "SQLite database", "Decisions, waste log, audit trail"],
    ],
)

add_heading("3.3 Encoding and Data Processing", level=2)
add_para("3.3.1 Data Fields")
add_para("date — sale date")
add_para("menu_item — dish name (8 items matching config.yaml: Pasta, Chicken Curry, Vegetarian Lasagne, Fish & Chips, Beef Burger, Jacket Potato, Salad Bowl, Soup of the Day)")
add_para("plates_sold — actual portions sold")
add_para("temperature_c, rainfall_mm — weather context")

add_para("3.3.2 Forecast Method")
add_para(
    "The autopilot uses same-weekday mean over the last 4 weeks as a transparent baseline. "
    "The trained ML model (models/best_model.joblib) is available via DemandPredictor.predict() "
    "for enhanced forecasting. Forecast confidence is backtested over 14 days and displayed as "
    "High / Moderate / Low."
)

add_heading("3.3.3 Evaluation Results", level=3)
add_table(
    ["Metric", "Value"],
    [
        ["Dataset size", "8,768 sales records"],
        ["Date range", "2022-01-01 to 2024-12-31"],
        ["Menu items", "8 dishes"],
        ["Forecast confidence", "Displayed per run (High / Moderate / Low)"],
        ["Waste reconciliation", "Prepared vs. sold from real CSV data"],
        ["Autonomy", "Low/medium auto-approved; high-risk escalated"],
        ["Safety buffer", "10% default (configurable in sidebar)"],
        ["Manager approval threshold", "£300 (config.yaml)"],
    ],
)

doc.add_page_break()

# =====================================================================
# SECTION 4
# =====================================================================
add_heading("Section 4 — Use Case Explanation with Evidence", level=1)

add_heading("4.1 Step-by-Step Workflow Execution", level=2)
add_para(
    "The web application submitted the cafeteria data directly to the agent pipeline. The next "
    "six steps follow one daily cycle through approval. The UI screenshots appear separately "
    "in Section 4.2."
)
add_para("Figure 2. Today tab — AI metrics and high-risk escalations")
add_image("ss_01_home.png", "Figure 2. Today tab — AI metrics and high-risk escalations", width=5.8)
add_para(
    "Step 1. On page load, Autopilot runs automatically and reconciles the latest real day "
    "against cafeteria_sales.csv. The Today tab displays planning date, forecast confidence, "
    "actions handled by AI, and high-risk items needing manager decision."
)
add_para(
    "Step 2. High-risk escalations (donations, discounts >30%, orders >£300, menu changes) show "
    "Approve / Reject buttons for manager sign-off."
)

add_para("Figure 3. Prep plan — AI vs manager quantities per dish")
add_image("ss_02_prep_plan.png", "Figure 3. Prep plan — AI vs manager quantities per dish", width=5.8)
add_para(
    "Step 3. The Prep plan table shows AI-suggested quantities vs. manager-adjusted quantities. "
    "The manager can edit 'Your prep qty' per dish and click Accept or Reject."
)

add_para("Figure 4. Supplier orders — ingredients, costs and approvals")
add_image("ss_03_supplier_orders.png", "Figure 4. Supplier orders — ingredients, costs and approvals", width=5.8)
add_para(
    "Step 4. Supplier orders display ingredients, AI order quantities, unit costs and totals. "
    "The manager checks 'Approve?' boxes and clicks 'Send approved orders' or 'Hold all orders.'"
)

add_para("Figure 5. Customers tab — flash deals and pre-orders")
add_image("ss_04_customers.png", "Figure 5. Customers tab — flash deals and pre-orders", width=5.8)
add_para(
    "Step 5. The Customers tab shows flash deals (discounted surplus food) and today's menu with "
    "'I'm coming' pre-order buttons — moving surplus food before it is wasted."
)

add_heading("4.2 Use Case with Evidence", level=2)
add_para(
    "Step-by-step example using real data:"
)
add_para("1. Data ingestion: cafeteria_sales.csv loaded — 8,768 records across 8 menu items.")
add_para("2. Forecast: DemandPredictor forecasts covers per dish for tomorrow using same-weekday mean.")
add_para("3. Prep plan: KitchenAgent generates prep list with safety buffer (10% default).")
add_para("4. Supplier orders: KitchenAgent generates orders based on recipes and current stock.")
add_para("5. Reconciliation: Autopilot compares prepared vs. actual sold from real data; logs waste.")
add_para("6. Waste actions: Proposes donations, repurposing, or discounts for leftovers.")
add_para("7. High-risk escalation: Orders >£300, menu changes, or NGO contacts wait for manager approval.")

add_para("Figure 6. Insights tab — weekly report and decision log")
add_image("ss_05_insights.png", "Figure 6. Insights tab — weekly report and decision log", width=5.8)
add_para(
    "Weekly report shows waste portions, waste cost, meals donated, food rescued. Decision log "
    "records manager actions and agent decisions with reasons, timestamps, and autonomy tiers."
)

add_para("Figure 7. Ask AI tab — grounded chat interface")
add_image("ss_06_ask_ai.png", "Figure 7. Ask AI tab — grounded chat interface", width=5.8)
add_para(
    "Chat interface for asking about waste, orders, forecasts. Natural-language replanning "
    "(e.g., '50 extra people at 1pm'). LLM-backed responses with fallback to rule-based mode if "
    "no provider configured."
)

doc.add_page_break()

# =====================================================================
# SECTION 5
# =====================================================================
add_heading("Section 5 — Conclusions & References", level=1)

add_heading("5.1 Conclusions, Social, Legal and Ethical Issues", level=2)
add_para(
    "The Kitchen AI system demonstrates how autonomous agents can reduce food waste in cafeterias. "
    "By combining demand forecasting, autonomous prep planning, supplier ordering, and waste "
    "reconciliation — with manager oversight for high-risk actions — the system closes the loop "
    "between kitchen preparation and customer demand."
)
add_para("Key achievements:")
add_para("Real data from 8,768 sales records drives all forecasts and decisions.", bold=False)
add_para("3-agent pipeline runs autonomously; manager only sees high-risk calls.", bold=False)
add_para("Customers tab reduces waste on the demand side via flash deals and pre-orders.", bold=False)
add_para("Full decision audit trail in SQLite.", bold=False)

add_para("Social, Legal and Ethical Issues:")
add_para("• Privacy: No personal customer data stored; only dish names and quantities.")
add_para("• Fairness: Forecast uses same-weekday baseline, transparent and explainable.")
add_para("• Accountability: Every decision logged with reason, tier, and approver.")
add_para("• Over-reliance risk: High-risk actions always require human approval.")

add_heading("5.2 Retest Plan", level=2)
add_para(
    "Replay a day's sales and verify waste reconciliation matches. Test high-risk escalation with "
    "orders >£300. Verify flash deals reduce leftover portions. Confirm decision log captures "
    "all manager actions."
)

add_heading("5.3 References", level=2)
add_para("Streamlit documentation: https://docs.streamlit.io/")
add_para("XGBoost: https://xgboost.readthedocs.io/")
add_para("scikit-learn: https://scikit-learn.org/")
add_para("config.yaml — project configuration (menu, suppliers, autonomy, LLM)")

# =====================================================================
# SAVE
# =====================================================================
doc.save(OUTPUT)
print(f"Report saved to: {OUTPUT}")
print("Screenshot folder expected:", IMG_DIR)