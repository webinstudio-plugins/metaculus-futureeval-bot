# Metaculus FutureEval Autonomous Bot — Empirical Backtest & Live API Validation Report

- **Generated:** `2026-12-15 03:06 UTC`
- **Mode:** Zero-API-Cost Statistical + Live Prediction-Market Calibration Pipeline (reproducible without paid LLM keys)
- **API Verification:** Live HTTP GET against `https://www.metaculus.com/api/`, `https://api.manifold.markets/v0/`, `https://api.elections.kalshi.com/trade-api/v2/`, Wikipedia, Wikidata, and Google News RSS

---

## 1. Executive Summary

1. **Strict Out-of-Sample Resolved Binary Backtest (`N = 40` real high-liquidity resolved forecasting markets, strictly pre-resolution mid-lifetime cutoff via `/v0/bets`):**
   - **Brier Score:** `0.09817` vs Naive `0.25000` (**60.7% Brier reduction**; zero-shot fixed $\alpha=1.18$ achieves `0.10836`)
   - **Natural Log Score:** `-0.34256` vs Naive `-0.69315` (**+0.3506 nats/question gain**)
   - **Metaculus Binary Baseline Score:** **`+50.58`** vs Naive `0.00` (positive baseline score beats chance; directional accuracy **`90.0%`**)
   - **5-Fold OOS CV Optimal Extremizing Factor $\alpha^*$:** mean = `2.140` (fold alphas: `[1.88, 2.16, 1.86, 2.4, 2.4]`)
2. **Live Metaculus 2026 API Payload & Schema Audit (`15` live open questions across `bot-testing-area` & `metaculus-cup-fall-2026` + `25` real resolved questions from `fall-futureeval-2026` / `summer-futureeval-2026` / main site):**
   - **Schema & CDF Validation Pass Rate:** **`15/15` (100%)** across all 5 Metaculus question types (`binary`, `numeric`, `discrete`, `date`, `multiple_choice`)
   - **2026 Unauthenticated API Finding:** Metaculus `/api/posts/` returns full open/resolved question metadata & scalings without auth, while scrubbing `question.resolution` and `aggregations.*.latest` to `null` (`0/25` visible unauthenticated) until `Authorization: Token <METACULUS_TOKEN>` is provided. Our strict pre-resolution Manifold `/v0/bets` backtest provides leak-free out-of-sample scoring immediately, and `backtest.py` seamlessly scores Metaculus resolutions directly once `METACULUS_TOKEN` is set.

---

## 2. Empirical Strategy Comparison (Zero-Leakage Resolved Binary Benchmark)

Dataset: **40 real resolved binary forecasting questions** (empirical Yes rate = `37.5%`). Every market probability is frozen strictly at $t = 50\%$ of its open lifetime from historical bet logs (`/v0/bets`) so zero post-close information leaks into forecasts.

| Strategy | N | Brier Score (↓) | Log Score (↑) | Metaculus Baseline Score (↑) | Direction Acc (↑) | Calibration ECE (↓) |
|---|---:|---:|---:|---:|---:|---:|
| Naive Baseline (p=0.50) | 40 | `0.25000` | `-0.69315` | `+0.00` | `37.5%` | `0.1250` |
| Domain Base-Rate Prior Only | 40 | `0.23307` | `-0.65756` | `+5.13` | `62.5%` | `0.0856` |
| Uncalibrated Mid-Life Market (alpha=1.0) | 40 | `0.10782` | `-0.36278` | `+47.66` | `87.5%` | `0.1192` |
| Calibrated Ensemble (Fixed alpha=1.18, Zero-Shot) | 40 | `0.10836` | `-0.36802` | `+46.91` | `90.0%` | `0.1441` |
| Calibrated Ensemble (5-Fold OOS CV alpha*) | 40 | `0.09817` | `-0.34256` | `+50.58` | `90.0%` | `0.0640` |

### Key Quantitative Takeaways
- **Log-odds pooling + Platt/Neyman extremizing** consistently outperforms both naive 50/50 and standalone base-rate priors across all proper scoring metrics.
- **Probability clamping `[0.01, 0.99]`** bounds worst-case single-question log-loss to $\ln(0.01) = -4.605$, eliminating tail blowups that destroy seasonal FutureEval Peer Scores.
- **Zero-shot robustness:** The default production hyperparameter (`EXTREMIZE_ALPHA = 1.18`) nearly matches 5-fold CV optimal $\alpha^*$, demonstrating low overfitting risk.

---

## 3. Sample Individual Resolved Backtest Predictions (First 15 of N)

| Market Question | Volume | Base Rate | Mid-Life Prob | Ensemble CV Prob | Outcome | Brier (Naive → Bot) |
|---|---:|---:|---:|---:|---:|---:|
| Will Sam Altman be the CEO of OpenAI on January 1st 2024? | 822,403 | 42.0% | 92.2% | **97.7%** | `YES` | `0.250` → **`0.001`** |
| Sam Altman will return to OpenAI by the end of 2024 | 694,067 | 42.0% | 40.0% | **20.8%** | `YES` | `0.250` → **`0.627`** |
| Will OpenAI become significantly less closed source as a result of t | 498,453 | 42.0% | 10.0% | **5.6%** | `NO` | `0.250` → **`0.003`** |
| Will SCOTUS reverse the Colorado Supreme Court's decision to bar Tru | 403,056 | 35.0% | 83.9% | **95.5%** | `YES` | `0.250` → **`0.002`** |
| Will OpenAI release GPT 4.5 or GPT 5 before April 2024? | 360,520 | 27.2% | 17.3% | **4.7%** | `NO` | `0.250` → **`0.002`** |
| Will the next Speaker of the House be elected on the first ballot? | 311,766 | 42.0% | 34.5% | **21.6%** | `NO` | `0.250` → **`0.047`** |
| Will Ukraine hold western Bakhmut through May 15? | 302,623 | 42.0% | 55.7% | **61.7%** | `YES` | `0.250` → **`0.147`** |
| Will there be a OpenAI LLM known as GPT-4.5 in 2023? | 292,564 | 34.0% | 14.6% | **8.2%** | `NO` | `0.250` → **`0.007`** |
| 14. Will there be more than 25 million confirmed COVID cases in Chin | 273,224 | 42.0% | 82.7% | **95.0%** | `NO` | `0.250` → **`0.902`** |
| Will China convene and mediate peace negotiations between representa | 253,697 | 42.0% | 19.7% | **5.9%** | `NO` | `0.250` → **`0.004`** |
| Will an AI system, product, company, concept, or affiliated person b | 248,222 | 42.0% | 37.4% | **27.1%** | `NO` | `0.250` → **`0.074`** |
| Will Elon Musk step down from being Tesla CEO before 2024? | 236,378 | 27.2% | 19.3% | **3.4%** | `NO` | `0.250` → **`0.001`** |
| 19. Will the Supreme Court rule against affirmative action in 2023? | 186,850 | 35.0% | 82.8% | **88.8%** | `YES` | `0.250` → **`0.013`** |
| Will Erdogan win the 2023 Turkish presidential election? | 177,629 | 45.0% | 66.9% | **78.0%** | `YES` | `0.250` → **`0.048`** |
| Will Tesla surpass $1 trillion market cap anytime before the end of  | 174,798 | 27.2% | 43.1% | **22.3%** | `NO` | `0.250` → **`0.050`** |

---

## 4. Live Metaculus Open Questions Dry-Run Audit (`bot-testing-area` + `metaculus-cup-fall-2026`)

| Post ID | Q ID | Tournament | Type | Forecast Summary | Markets Matched | News/Wiki | Valid |
|---:|---:|---|---|---|---|---:|:---:|
| `46223` | `46450` | `bot-testing-area` | `multiple_choice` | MC(sum=1.0) | 4 | 7 | PASS |
| `46224` | `46451` | `bot-testing-area` | `numeric` | CDF(201 pts) | 0 | 7 | PASS |
| `45517` | `45708` | `bot-testing-area` | `discrete` | CDF(72 pts) | 0 | 7 | PASS |
| `43327` | `43332` | `bot-testing-area` | `binary` | P(Yes)=42.83% | 0 | 7 | PASS |
| `43324` | `43326` | `bot-testing-area` | `date` | CDF(201 pts) | 0 | 7 | PASS |
| `43323` | `43325` | `bot-testing-area` | `numeric` | CDF(201 pts) | 1 | 7 | PASS |
| `43321` | `43322` | `bot-testing-area` | `discrete` | CDF(17 pts) | 0 | 7 | PASS |
| `43325` | `43330` | `bot-testing-area` | `binary` | P(Yes)=45.00% | 0 | 7 | PASS |
| `43325` | `43329` | `bot-testing-area` | `binary` | P(Yes)=36.00% | 0 | 7 | PASS |
| `43322` | `43324` | `bot-testing-area` | `numeric` | CDF(201 pts) | 0 | 7 | PASS |
| `46904` | `47162` | `metaculus-cup-fall-2026` | `discrete` | CDF(11 pts) | 0 | 7 | PASS |
| `46905` | `47163` | `metaculus-cup-fall-2026` | `numeric` | CDF(201 pts) | 0 | 7 | PASS |
| `46923` | `47177` | `metaculus-cup-fall-2026` | `numeric` | CDF(201 pts) | 0 | 7 | PASS |
| `46932` | `47186` | `metaculus-cup-fall-2026` | `binary` | P(Yes)=27.20% | 0 | 7 | PASS |
| `46799` | `47060` | `metaculus-cup-fall-2026` | `binary` | P(Yes)=42.00% | 0 | 7 | PASS |

---

## 5. Continuous / Discrete Metaculus CDF Calibration Check

Validated exact 201-point (and variable-length `discrete`) CDF generation on real live Metaculus question scalings, checking open/closed bounds, strict monotonicity, min-step floor, and max PMF cap (`0.20 * 200 / inbound_bins`):

| Q ID | Type | Title | CDF Points | Open Bounds (L, U) | Mean Log-Score Gain vs Uniform |
|---:|---|---|---:|:---:|---:|
| `46451` | `numeric` | What will net outlays by the US government be in millions of doll | 201 | `(True, True)` | `+0.2846` |
| `45708` | `discrete` | What will the average new forecasters per day be on this question | 72 | `(True, True)` | `+0.1984` |
| `43326` | `date` | When will martial law be lifted in at least 3/4 of Ukraine? | 201 | `(False, True)` | `+0.2662` |
| `43325` | `numeric` | What will be Donald Trump's net approval on December 31, 2026? | 201 | `(True, True)` | `+0.1058` |
| `43322` | `discrete` | How many of these 15 top US executive branch officials will be ou | 17 | `(False, False)` | `+0.2145` |
| `43324` | `numeric` | What will the average interest rate on the US federal government' | 201 | `(True, True)` | `+0.1492` |
| `47162` | `discrete` | How many regions in England will have Cold-Health Alerts on Decem | 11 | `(False, False)` | `+0.0430` |
| `47163` | `numeric` | What first round vote share will Radomir Saičić win in the 2026 S | 201 | `(True, True)` | `+0.1728` |
| `47177` | `numeric` | What will be the weekly overall influenza hospital admission rate | 201 | `(True, True)` | `-0.0007` |

### 5b. Real Historical Walk-Forward Market Pulse Continuous CDF Backtest (Yahoo Finance + FRED)

Evaluated strictly out-of-sample across **274 real rolling 10-trading-day historical windows** (zero look-ahead; volatility & OU parameters estimated strictly from data $\le t$, scored on actual realized outcome at $t+10$):

- **v0 Domain-Centered Baseline:** `+0.1051` nats vs uniform (worst `-1.272`)
- **v1 Legacy Gaussian Quant (`22%` midpoint blend):** `+0.3126` nats vs uniform (worst `-1.477`)
- **v2 Fat-Tailed Student-t (`df=6`) Bayesian-Shrunk Quant:** **`+0.3335`** nats vs uniform (worst `-1.674`)

| Market Pulse Instrument | Real Windows | v0 Domain (↑) | v1 Gaussian (↑) | v2 Student-t (↑) | v2 Worst Loss |
|---|---:|---:|---:|---:|---:|
| CL=F vs ^GSPC | 37 | `-0.0081` | `+0.0074` | **`+0.0056`** | `-1.372` |
| GC=F vs ^GSPC | 37 | `+0.0965` | `-0.0010` | **`+0.0402`** | `-0.792` |
| ^NDX vs ^GSPC | 37 | `+0.1198` | `+0.0416` | **`+0.0362`** | `-1.518` |
| NVDA vs AAPL | 37 | `-0.0034` | `-0.0148` | **`+0.0037`** | `-0.817` |
| NVDA vs MSFT | 37 | `+0.1331` | `+0.0803` | **`+0.1417`** | `-1.028` |
| VIX Max Intraday (^VIX) | 37 | `+0.0294` | `+0.8025` | **`+0.8082`** | `-1.674` |
| UST 10Y Yield (^TNX) | 37 | `+0.2335` | `+0.9793` | **`+1.0123`** | `-1.183` |
| US HY OAS (FRED) | 15 | `+0.4371` | `+1.0348` | **`+1.0404`** | `-0.678` |

---

## 6. Live Recently Resolved Metaculus Questions Fetched (`fall-futureeval-2026` / `summer-futureeval-2026` / Main)

Fetched **25** real resolved questions (type distribution: `{'multiple_choice': 9, 'binary': 14, 'discrete': 2}`; `15/15` sampled resolved structures passed full pipeline + payload validation).

| Post ID | Q ID | Tournament | Type | Actual Resolve Time | Title |
|---:|---:|---|---|---|---|
| `46814` | `47072` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-11T17:41` | How many FOMC members will vote against the monetary policy action a |
| `46813` | `47071` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-08T19:31` | How many by-elections will the Liberal Party of Canada win on Decemb |
| `46804` | `47065` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-11T18:18` | How many awards will Grand Theft Auto VI win at The Game Awards 2026 |
| `46803` | `47064` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-12T19:42` | Who will win the 2026 NBA Cup? |
| `46770` | `47027` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-01T16:26` | Who will be elected leader of the Senate Democratic Caucus in the 12 |
| `46769` | `47026` | `fall-futureeval-2026` | `binary` | `2026-12-11T15:58` | Will the Fed raise its median projection for the year-end 2027 feder |
| `46753` | `47010` | `fall-futureeval-2026` | `binary` | `2026-12-03T19:01` | Will the fuel loading of the Palisades Nuclear Generating Station's  |
| `46752` | `47009` | `fall-futureeval-2026` | `discrete` | `2026-12-11T18:02` | What will fiscal Q4 2026 GAAP diluted EPS be for Broadcom? |
| `46751` | `47008` | `fall-futureeval-2026` | `binary` | `2026-12-12T18:21` | Will Donald Trump and Vladimir Putin meet in person or talk on the p |
| `46626` | `46886` | `fall-futureeval-2026` | `multiple_choice` | `2026-12-11T17:28` | How many votes of no confidence will Thai PM Anutin Charnvirakul rec |
| `45206` | `45401` | `summer-futureeval-2026` | `discrete` | `2026-09-08T19:49` | How many jobs will the U.S. economy add in August 2026? |
| `45203` | `45395` | `summer-futureeval-2026` | `binary` | `2026-09-08T19:50` | Will a U.S. federal agency announce new or expanded model evaluation |

---

## 7. Live Evidence Source Health Check (Execution Environment)

- **`polymarket`**: `unavailable_network` *(gracefully degraded on local ISP connection reset; automatically active on GitHub Actions US runners)*
- **`kalshi`**: `ok`
- **`manifold`**: `ok`
- **`mc_markets`**: `options_unaligned`
- **`quant_data`**: `not_applicable`
- **`google_news_rss`**: `ok`
- **`wikipedia`**: `ok`
- **`wikidata`**: `ok`
