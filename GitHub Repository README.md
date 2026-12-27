# Spend It Right — AI-Native Creator Campaign Co-Pilot

> **UDGAM '27 EnCode × Live2.ai Challenge Submission**  
> Turning a plain-language campaign goal and budget into an explainable, risk-adjusted creator spending plan that adapts when a brand manager pushes back.

---

## 1. Overview

**Spend It Right** replaces traditional creator search filters and static analytics dashboards with an AI-native planning co-pilot. Given a natural-language brief (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh"*), the system:

1. **Parses Campaign Intent** without mandatory forms or filter dropdowns.
2. **Coordinates Three Specialist Agents** behind one unified decision view:
   - **Trend Scout**: Forecasts rising vs. fading topics over upcoming weeks.
   - **Influencer Intel**: Predicts each creator's next-post performance relative to their baseline with an **80% prediction interval** using a trained quantile regression model.
   - **Campaign Auditor**: Flags unusual engagement patterns and brand-safety mismatches as verification checks.
3. **Explains Trade-Offs & Falsifiers**: Surfaces why each creator was selected, what was given up, and what would prove the plan wrong.
4. **Re-Optimizes on Pushback**: Updates allocations live when the manager asks *"Why not this creator?"* or *"Cut the budget to ₹6,00,000"*.

---

## 2. System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   Brand Manager (Plain-Language Goal)                │
│     "Launching a sunscreen for college students — ₹10,00,000"        │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                 Intent & Constraint Parser (LLM Layer)               │
│   Extracts target audience, topic seeds, exclusions, & budget cap    │
│   (Strict rule: LLM never generates or alters numeric predictions)   │
└───────────┬──────────────────────┬───────────────────────┬───────────┘
            ▼                      ▼                       ▼
┌───────────────────┐  ┌───────────────────────┐  ┌────────────────────┐
│    Trend Scout    │  │   Influencer Intel    │  │  Campaign Auditor  │
│  Time-series topic│  │ Trained LightGBM      │  │ Anomaly detection  │
│  velocity & decay │  │ Quantile Model        │  │ & brand-fit check  │
│  (4-wk horizon)   │  │ (q10, q50, q90)       │  │ (p_audit score)    │
└───────────┬───────┘  └───────────┬───────────┘  └────────┬───────────┘
            └──────────────────────┼───────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│           Conflict Resolver & Constrained Budget Optimizer           │
│  • Computes risk-adjusted expected utility                           │
│  • Downgrades conflicted creators to capped test tranches            │
│  • Generates counterfactuals ("Why not X?", "Cut to ₹6,00,000")      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│               Interactive Web Co-Pilot (Goal → Approved Plan)        │
└──────────────────────────────────────────────────────────────────────┘
```

### Settling Agent Disagreements
When **Trend Scout** flags a fast-growing topic for a creator while **Campaign Auditor** detects an engagement anomaly (`p_audit > 0.35`) or **Influencer Intel** reports wide interval uncertainty (`q90 - q10`), the solver:
1. Applies an uncertainty penalty to expected lift and weights by `(1 - p_audit)`.
2. Caps spend at a **single-post verification tranche** instead of a multi-post retainer.
3. Surfaces an explicit conflict note explaining the trade-off to the manager.

---

## 3. Repository Structure

```text
spend-it-right/
├── data/
│   ├── raw/                  # Public creator & post logs (gitignored; download script provided)
│   ├── processed/            # Point-in-time feature snapshots & temporal train/test splits
│   └── simulated_rates.json  # Explicitly labeled [Simulated] creator rate cards & briefs
├── src/
│   ├── data_pipeline.py      # Ingestion, creator ID anonymization, & leakage-free feature engineering
│   ├── trend_scout.py        # Topic clustering & rolling velocity forecaster
│   ├── influencer_intel.py   # LightGBM quantile regressor (q10, q50, q90) training & inference
│   ├── campaign_auditor.py   # Engagement anomaly detector & brand-safety classifier
│   ├── optimizer.py          # Budget solver, conflict resolution, & counterfactual re-planner
│   └── evaluate.py           # Runs the 4 mandatory validation checks & outputs metrics
├── app/
│   ├── backend/              # FastAPI service exposing /plan, /pushback, and /explain endpoints
│   └── frontend/             # Interactive web UI (goal intake, plan table, trade-off drawer)
├── report/
│   └── spend_it_right_report.pdf
├── requirements.txt
└── README.md
```

---

## 4. Data Sources, Privacy & Leakage Controls

- **Public Data Only**: Built using publicly available creator post logs (timestamps, captions/tags, views, likes, comments). No private accounts are scraped, and no creators are contacted.
- **Anonymization**: All creator handles and names are hashed (`creator_001` … `creator_N`) across training tables, logs, and the UI.
- **Temporal Integrity**: Features for any post at timestamp `t` are computed strictly from posts published before `t`. Any post-hoc fields recorded at scrape time (such as current follower count) are flagged in `feature_manifest.json` and ablated in evaluation.
- **Simulated Figures Labeled**: Creator pricing, brand briefs, and simulated campaign payouts are tagged `[Simulated]` throughout the interface and reports.

---

## 5. Reproducibility & Setup

### Prerequisites
- Python 3.10+
- Node.js 18+ (for the web co-pilot frontend)

### Step 1: Install Dependencies
```bash
git clone https://github.com/<your-org>/spend-it-right.git
cd spend-it-right
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Build Point-in-Time Features & Temporal Split
```bash
python src/data_pipeline.py --input data/raw/public_posts.parquet --cutoff-date 2026-08-01
```

### Step 3: Train `Influencer Intel` & Run the 4 Validation Checks
```bash
python src/influencer_intel.py --train data/processed/train.parquet --model-out artifacts/intel_lgbm.pkl
python src/evaluate.py --test data/processed/test.parquet --model artifacts/intel_lgbm.pkl
```

`evaluate.py` outputs a reproducible benchmark report covering:
1. **Temporal Holdout Accuracy** (RMSLE & rank correlation on future unseen posts)
2. **Baseline Comparison** (vs. creator's trailing rolling average and vs. LLM-only zero-shot estimate)
3. **80% Interval Calibration** (empirical coverage of `[q10, q90]` on test posts)
4. **Portfolio Policy Backtest** (realized holdout views of our ₹10,00,000 allocation vs. top-follower baseline)

### Step 4: Launch the Interactive Co-Pilot
```bash
# Terminal 1: Start API server
uvicorn app.backend.main:app --reload --port 8000

# Terminal 2: Start Web Interface
cd app/frontend && npm install && npm run dev
```

---

## 6. Known Limitations

- **Cold-Start Uncertainty**: Creators with fewer than 4 historical posts in a requested format exhibit wider `q10–q90` intervals and receive conservative budget weights.
- **Engagement vs. Checkout Attribution**: Public post metrics measure reach and audience engagement rather than direct e-commerce conversion.