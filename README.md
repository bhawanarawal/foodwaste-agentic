# Food Waste Agentic AI — Cafeteria Food Waste Reduction System

MSc AI Assessment Project — University of East London

## Overview

An agentic AI system that reduces food waste in cafeterias by forecasting daily demand per menu item, generating optimal prep lists and supplier orders, managing inventory with shelf-life tracking, and running a human-in-the-loop approval queue.

## System Architecture

```
Data Sources (sales, weather, holidays)
    ↓
1. Data Agent — cleans, enriches, validates
    ↓
2. Demand Predictor Agent — baselines + XGBoost/RF + SHAP + confidence
    ↓
3. Kitchen Agent — prep plan, supplier orders, inventory, alerts
                  + waste monitoring & action (discounts, donations, repurpose)
    ↓
Orchestrator → Simulator → day_log.csv / kitchen.db
    ↓
Streamlit dashboard — manager view, student view, chat, impact, decision log
    ↑________________________ feedback loop ________________________|
```

## Repository Structure

```
data/raw/                # Downloaded data — NEVER EDIT
data/processed/          # Generated features, day_log.csv, kitchen.db
config.yaml              # Menus, recipes, costs, thresholds
notebooks/01_eda.ipynb   # Exploratory data analysis
agents/
  data_agent.py
  demand_predictor.py
  kitchen_agent.py
orchestrator.py          # run_day(date): chains agents + logging
simulator.py             # Replays test year; weekly retrain feedback
app.py                   # Streamlit dashboard (manager + student + impact)
requirements.txt
tests/                   # Smoke tests
reports/figures/         # EDA, SHAP, strategy charts
```

## What the system does (implemented)

The three submitted agents keep their original names — `DataAgent`,
`DemandPredictor`, `KitchenAgent`. The Kitchen Agent now also covers the
waste-monitoring and action role, so the full observe → decide → act → learn
loop runs without adding a fourth agent.

| Capability | Where |
|---|---|
| Demand forecast (RF / XGBoost / baselines) + SHAP | `agents/demand_predictor.py` |
| Forecast confidence score (MAPE → 0–100 + label) | `DemandPredictor.forecast_confidence()` |
| Prep list, supplier orders, expiry alerts, approvals | `agents/kitchen_agent.py` |
| Leftover logging, waste calculation | `log_leftovers()`, `compute_waste()` |
| Surplus detection + last-hour discounts | `detect_surplus()`, `propose_discounts()` |
| Donation proposals to NGOs / food banks | `propose_donation()` |
| Repurposing suggestions (rice → fried rice) | `suggest_repurpose()` |
| Autonomy tiers — low (auto) / medium (one-tap) / high (manager) | `classify_risk()` |
| Decision log with plain-language reasons | `decision_log()`, `explain_decision()` |
| Impact metrics — kg rescued, £ saved, CO₂ avoided, meals donated | `impact_summary()` |
| Student menu, flash deals, pre-order, Waste Hero points | `app.py` + preorder/points methods |
| Menu voting that feeds the demand mix | `vote_menu()`, `vote_counts()` |
| Kitchen checklist + 5-second leftover tap | `app.py` |
| Weekly report (auto summary + download) | `weekly_report()` |
| Notifications (in-app, optional Telegram / webhook) | `notify()`, `get_notifications()` |
| Database-aware chat + natural-language replanning | `data_context()` + `app.py` chat |
| Autonomous daily cycle (plan → reconcile → act) | `autopilot.py` (`Autopilot.run()`) |

## Autopilot — the AI runs the day itself

The biggest manual burden was that nothing happened until someone clicked.
`autopilot.py` fixes that: on load it reads the real sales history and runs the
whole loop by itself.

1. **Plan the next day** — per-dish forecast (same-weekday mean over recent
   weeks), prep list, supplier orders, expected covers and menu mix.
2. **Reconcile the latest day** — prepared vs. actually sold from real data,
   real leftovers logged, waste priced.
3. **Act** — low-risk and (by default) medium-risk actions are approved
   automatically by the agent (`decided_by = autopilot`). High-risk actions
   (e.g. contacting an NGO) are escalated in one prominent panel.

It backs itself up with a **forecast confidence score** from a 14-day backtest
and records every run in `automation_runs`, so a day is never double-counted.
The manager only touches the dashboard for genuine high-risk calls.

Toggle it or force a re-run in the sidebar. Configuration lives in the
`autopilot` block of `config.yaml`.

## Autonomy tiers

| Risk | Examples | Behaviour |
|---|---|---|
| Low | log waste, notify students, update prep list | automatic, no approval |
| Medium | discount ≤ 30%, repurpose suggestions, quantity change ≤ 15% | auto-approved by autopilot (configurable), one tap when manual |
| High | contact NGO / donation, discount > 30%, menu change, large order | manager decides |

Thresholds live in the `autonomy` block of `config.yaml`; autopilot behaviour in
the `autopilot` block.

## Quick Start

```bash
# 1. Activate virtual environment
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download a dataset from Kaggle into data/raw/
#    Recommended: Smart Cafeteria Demand Forecasting (BNP Paribas)
#    or Food Waste Dataset from a University Canteen

# 4. Run EDA
jupyter notebook notebooks/01_eda.ipynb

# 5. Run the Streamlit dashboard
streamlit run app.py

# Optional: populate historical waste data with the simulator
python run_simulator.py

# Optional local LLM (offline AI assistant)
ollama serve          # already running if installed as a service
ollama pull llama3.2
```

## Demo flow (5 minutes)

1. **Autopilot** — open the app. It has already forecast tomorrow, built the
   prep list and orders, and reconciled the latest real day. The banner says
   exactly what it did; nothing needed clicking.
2. **Only high-risk decisions wait** — approve or reject the escalated donation
   in *Waiting for your decision*.
3. **Cook** — *Kitchen checklist* → tick tasks; tap **Low / Medium / High** to
   correct leftovers by hand if the kitchen disagrees with the AI.
4. **Students** — *Student menu* → enter a name, pre-order, claim a flash deal,
   vote for tomorrow's menu (votes feed the next forecast).
5. **Ask** — chat: *"How much did we waste last week?"* or *"We have 50 extra
   people at 1pm"* (it replans instantly).
6. **Measure** — impact KPIs, notifications and the weekly report recalculate
   from the database.

## Key Design Decisions

- **Time-based splits only** — no random train/test split (prevents future leakage)
- **Real vs simulated** — sales/weather/holidays are real; recipes/shelf-life/inventory are documented assumptions in `config.yaml`
- **Waste formula** — `waste = max(prepared − actual demand, 0) + expired stock`
- **Six strategies evaluated**: S0 manager rule, S1 naive, S2 moving average, S3 RF, S4 XGBoost, S5 full agentic

## License

Educational use — MSc AI assessment project.