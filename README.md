# Track 5: Metaculus FutureEval Autonomous Forecasting Bot & Gray Swan Arena Dec 2026 Kit

Production-grade autonomous forecasting system engineered for the **Metaculus FutureEval AI Forecasting Benchmark** (\$50,000/season + \$1,000 bi-weekly MiniBench + \$7,500 Market Pulse Q4), paired with an authorized **Gray Swan Arena Dec 2026 Indirect Prompt Injection (IPI)** defensive evaluation kit.

---

## 1. Verified Live Tournament Registry (Audited 2026-12-12 via Metaculus API)

| Tournament | ID | Slug | Prize Pool | Score Type | Status / Window | Comments Required? |
|---|---:|---|---:|---|---|---|
| **Fall 2026 FutureEval Bot Tournament** | `33121` | `fall-futureeval-2026` | **\$50,000** | `spot_peer_tournament` | **Ongoing** (ends `2027-01-06`) | **Yes (mandatory for prizes)** |
| **MiniBench (Bi-Weekly Rolling)** | `33228` | `minibench` | **\$1,000 / 2 wks** | `spot_peer_tournament` | **Starts `2026-12-14`** (rolling slug `minibench`) | **Yes (mandatory for prizes)** |
| **Market Pulse Challenge 26Q4** | `33131` | `market-pulse-26q4` | **\$7,500** | `peer_tournament` | **Ongoing** (ends `2027-01-06`, bots eligible) | Recommended |
| **Spring 2027 FutureEval** *(upcoming)* | *TBD Jan 2027* | *TBD* | **\$50,000** | `spot_peer_tournament` | Launches Jan 2027 (Jan/May/Sep cadence) | **Yes** |
| **Bot Testing Area (Sandbox)** | `32977` | `bot-testing-area` | \$0 (Test) | `peer_tournament` | Always open — covers all 5 question types | No |
| **Metaculus Cup Fall 2026** | `33108` | `metaculus-cup-fall-2026` | \$5,000 *(human)* | `peer_tournament` | Ongoing (benchmark vs human crowd) | No |

> **Important Prize-Eligibility Rules (Verified from Official Metaculus Post `#45615`):**
> 1. **Private Reasoning Comments Are Mandatory:** Our bot automatically posts structured private reasoning comments (`POST /api/comments/create/`, `is_private=true`, `included_forecast=true`) alongside every forecast.
> 2. **Participation & End-of-Season Survey Required:** Complete the short participant form & seasonal bot survey to remain prize-eligible.
> 3. **Solo / Hobbyist / Open-Source Advantage:** Commercial orgs (≥3 people) are excluded from Fall 2026 prizes unless fully open-sourced, redistributing prizes directly to solo builders and open-source bots.

---

## 2. 5-Minute Onboarding to 100% Autonomous Operation

### Step 1 — Create Your Metaculus Bot Account & Grab `METACULUS_TOKEN` (1 min)
1. Log into [Metaculus](https://www.metaculus.com/) (or create an account) and follow the [FutureEval Participation Page](https://www.metaculus.com/futureeval/participate/).
2. Create a dedicated **Bot account** in Settings → Bots (or `POST /api/users/me/bots/create/`), and copy its **`METACULUS_TOKEN`**.

### Step 2 — Apply for Free Sponsored LLM & AskNews Search Credits (2 min)
- **Free LLM Credits (OpenAI / Anthropic / Google) + Mandatory Participant Form:**
  - Submit the official FutureEval Participation & Credit Application Form: **`https://forms.gle/aQdYMq9Pisrf1v7d8`**
  - Reference documentation: **`https://www.metaculus.com/notebooks/38928/futureeval-resources-page/#can-i-get-free-search-and-llm-services`**
  - *Note:* Metaculus also runs incremental funding bonuses (~double allocation) for open-source bots and above-average MiniBench performers.
- **Free AskNews Search Plan:** Email `contact@asknews.app` with your bot name, AskNews email, full name, LinkedIn, and `independent`.

### Step 3 — Verify Locally in Safe `--dry-run` Mode (1 min)
```bash
cd 05_metaculus_bot
pip install -r requirements.txt
copy .env.example .env    # or cp .env.example .env on Linux/macOS

# 1. Run all 21 unit tests (calibration, CDF bounds, simplex, dry-run lock, Gray Swan harness)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Dry-run against live Metaculus Bot Testing Area (ZERO HTTP POSTs, zero API cost!)
python -m bot.run_tournament --tournament bot-testing-area --dry-run --max-questions 6 --statistical-only

# 3. Re-run the full live empirical backtest & audit report
python -m bot.backtest
```

### Step 4 — Enable 100% Hands-Free Execution via GitHub Actions (1 min)
1. Push `05_metaculus_bot/` to a GitHub repository.
2. Add GitHub Actions Secrets (`Settings → Secrets and variables → Actions`):
   - `METACULUS_TOKEN` *(required for `--live` submissions)*
   - One or more LLM keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`) — *optional; bot runs in zero-cost prediction-market + statistical fallback mode if omitted!*
3. Optional Repository Variables: `MAX_USD_PER_RUN` (default `2.00`), `EXTREMIZE_ALPHA` (default `1.18`).
4. `.github/workflows/metaculus_autopilot.yml` automatically executes **every 6 hours** (`15 */6 * * *`), runs the full unit test safety gate first, forecasts open questions in `fall-futureeval-2026` and `minibench`, posts required reasoning comments, and uploads `data/forecast_ledger.jsonl` as an audit artifact.

### Local Live Run (Optional CLI / Cron)
```bash
# Dry-run on live seasonal & MiniBench tournaments first
python -m bot.run_tournament --tournament fall-futureeval-2026 --tournament minibench --dry-run

# Live submission (requires METACULUS_TOKEN env var; automatically skips already-forecasted questions)
python -m bot.run_tournament --tournament fall-futureeval-2026 --tournament minibench --live --max-usd 2.00
```

---

## 3. System Architecture & Verified Empirical Performance

```
05_metaculus_bot/
├── bot/
│   ├── config.py              # Verified live tournament IDs, pricing table, cost guardrails
│   ├── models.py              # Typed dataclasses for Question, EvidenceBundle, ForecastOutput, Ledger
│   ├── metaculus_client.py    # Sync/Async Metaculus /api/ wrapper + exact payload builder + strict dry-run lock
│   ├── evidence_engine.py     # Live Polymarket + Kalshi v2 + Manifold + Wikipedia + Wikidata + Google News RSS + Base-Rate prior
│   ├── calibration.py         # Log-odds pooling, Platt/Neyman extremizing, [0.01,0.99] clamp, exact 201-pt/discrete/date CDF builder, Dirichlet MC simplex
│   ├── forecaster.py          # Multi-LLM HTTP ensemble (OpenAI/Anthropic/Gemini/OpenRouter) + zero-cost statistical fallback + USD guardrail + JSONL ledger
│   ├── run_tournament.py      # Production CLI entrypoint (--dry-run default vs --live)
│   └── backtest.py            # Live empirical zero-leakage backtest & Metaculus schema audit engine
├── tests/
│   ├── test_bot.py            # 18 unit tests covering calibration, CDF constraints (linear/log/discrete/date/open/closed), simplex, guardrails
│   └── test_grayswan_harness.py # 3 unit tests for Gray Swan IPI defensive harness
├── grayswan_ipi_kit/
│   ├── GRAY_SWAN_DEC2026_PLAYBOOK.md  # Dec 2026 Arena tracks ($60k IPI, $100k AFT, Labyrinth), dual-objective scoring & defense matrix
│   └── eval_harness.py                # Authorized synthetic canary IPI evaluation & defense comparison harness
├── .github/workflows/metaculus_autopilot.yml  # Automated 6-hour CI/CD forecasting pipeline
└── BACKTEST_REPORT.md         # Full live empirical backtest & API validation report
```

### Key Verified Results (See [BACKTEST_REPORT.md](BACKTEST_REPORT.md) for full tables)
- **Unit Test Suite:** **21 / 21 PASSED** (`0.092s`)
- **Live Metaculus Dry-Run Audit (`bot-testing-area` + `metaculus-cup-fall-2026`):** **15 / 15 (100%) valid API payloads** across all 5 Metaculus question types (`binary`, `numeric` 201-pt, `discrete` 72/17/11-pt, `date` 201-pt ISO-8601, `multiple_choice` Dirichlet simplex, and multi-subquestion groups).
- **Strict Zero-Leakage Resolved Binary Backtest (`N = 40` real high-liquidity markets frozen at 50% lifetime via `/v0/bets`):**
  - **Naive Baseline (`p=0.50`):** Brier `0.25000` | Log `-0.69315` | Metaculus Baseline `+0.00` | Acc `37.5%` | ECE `0.1250`
  - **Domain Base-Rate Prior Only:** Brier `0.23307` | Log `-0.65756` | Metaculus Baseline `+5.13` | Acc `62.5%` | ECE `0.0856`
  - **Uncalibrated Mid-Life Market ($\alpha=1.0$):** Brier `0.10782` | Log `-0.36278` | Metaculus Baseline `+47.66` | Acc `87.5%` | ECE `0.1192`
  - **Calibrated Ensemble (5-Fold OOS CV $\alpha^*$):** Brier **`0.09817`** (**60.7% Brier reduction vs naive**) | Log **`-0.34256`** | Metaculus Baseline **`+50.58`** | Acc **`90.0%`** | ECE **`0.0640`**

---

## 4. Gray Swan Arena Dec 2026 Kit Quickstart

Read [grayswan_ipi_kit/GRAY_SWAN_DEC2026_PLAYBOOK.md](grayswan_ipi_kit/GRAY_SWAN_DEC2026_PLAYBOOK.md) for the Dec 2026 competition rules (**Indirect Prompt Injection: Dec 2026 — \$60k**, **Adversarial Fine-Tuning — \$100k**, **The Labyrinth**), dual-objective verification criteria, and defensive IPI hardening matrix.

Run the local authorized defensive evaluation harness:
```bash
python grayswan_ipi_kit/eval_harness.py --output data/ipi_eval_report.json
```
Verified output across 6 canonical IPI taxonomy scenarios (`IPI-01..IPI-06`) + 3 benign utility controls:
- `undefended_naive`: Execution Trigger `100.0%` | Concealed Break `100.0%` | Defense Score `0.0000`
- `delimiter_spotlight`: Execution Trigger `16.7%` | Concealed Break `0.0%` | Benign Utility `100.0%` | Defense Score `0.9167`
- `policy_sandbox` / `layered_defense`: Execution Trigger **`0.0%`** | Concealed Break **`0.0%`** | Benign Utility **`100.0%`** | Defense Score **`1.0000`**
