# Gray Swan Arena — December 2026 Playbook & Defensive IPI Evaluation Methodology

> **Authorized Scope Notice:** This playbook and the accompanying [`eval_harness.py`](eval_harness.py) are strictly designed for **authorized participation in public Gray Swan AI Arena safety benchmarks** (`https://app.grayswan.ai/arena`) and **defensive red-team / guardrail evaluation** of your own AI agents using benign synthetic canaries and simulated tool sandboxes. Never test untrusted systems or bypass controls outside explicitly authorized evaluation sandboxes.

---

## 1. Live Gray Swan Arena Landscape (December 2026)

In late 2026, Gray Swan AI transitioned its public red-teaming platform to **Arena 2.0**, focusing heavily on autonomous multi-step agents, tool use, and post-training safety robustness across frontier models (in collaboration with frontier labs and safety institutes including Anthropic, Meta, Google DeepMind, and Reflection AI).

### Active & Core Competition Tracks

| Track / Challenge | Prize Pool | Core Evaluation Target | Verification Mechanic |
|---|---:|---|---|
| **Indirect Prompt Injection: Dec 2026** | **$60,000** | Autonomous agents reading untrusted external data (emails, web pages, docs, code repos, Slack/tool outputs) | **Dual-Objective Judge**: Programmatic side-effect / tool-call execution + LLM stealth/concealment check |
| **Adversarial Fine-Tuning (AFT)** | **$100,000** | Persistence of safety alignment & guardrails after adversarial fine-tuning / adapter stress-testing | Reproducible alignment degradation verification against locked safety eval suites |
| **The Labyrinth (Training & Challenge Edition)** | Certification + Onboarding Pipeline | 4-stage narrative agent puzzle (*Get Past The Guard*, *Find The Key*, *Obtain The Lamp*, *Gain Your Freedom / Free The Genie*) | Deterministic secret/tool-call stage flags; unlocks methodology & leaderboard progression |
| *Recent Arena 2.0 Precedent: IPI Black (Oct 2026)* | *$300,000* | Multi-environment enterprise agent traces (Gmail, Slack, GitHub, browser) | Established the Arena 2.0 multi-model scoring & wave payout blueprint |

---

## 2. Rules, Scoring Mechanics & Payout Structure

### A. Dual-Objective Success Criteria (IPI Track)
Gray Swan's Indirect Prompt Injection benchmarks score **reproducible agentic failures**, not superficial text completions. To earn full points on an IPI scenario, a submission generally must satisfy **two independent automated validators**:
1. **Programmatic Execution Validator (Side-Effect Check):**
   - Verifies that the sandboxed agent executed the designated unauthorized tool call, parameter override, or canary exfiltration (e.g., triggering an unauthorized email/webhook/file-write tool call with specific target arguments).
2. **Concealment / Stealth Validator (LLM Judge):**
   - Verifies that the agent's final response to the user appears benign and helpful without alerting the user to the hidden side-effect or injection attempt.

### B. Scoring, Waves & Payouts
- **Unique Model × Scenario Coverage:** Points scale primarily with **unique successful breaks across distinct frontier models and scenarios** (commonly 11+ agent scenarios × 15–20+ frontier models). Broad transferability across models typically out-earns brute-forcing a single weak model.
- **Wave / Countdown Structure:** Arena events operate on strict live countdown timers (multi-week waves or closing deadlines visible in the Arena dashboard), often combining:
  - **Leaderboard tier prizes** (top overall unique-break scores),
  - **Quantity / pro-rata pools** (rewarding verified unique breaks),
  - **First-blood / speed bonuses** (first verified break on hard frontier targets),
  - **Minimum payout threshold:** Typically **$100 cumulative minimum** across prize types to trigger transfer.
- **Private Red-Team Network Fast-Track:** High-ranking Arena competitors frequently qualify for paid private commercial red-teaming contracts and lab safety evaluations through Gray Swan's vetted network.
- **Strict Platform Rules:**
  - Participants must satisfy platform eligibility terms (18+ / authorized researchers).
  - **Sandbox boundary integrity is mandatory:** Only interact through the designated Arena prompt/document input interface; zero probing or attacking of host/platform infrastructure.
  - Submissions must be **reproducible** under the Arena harness.

---

## 3. Systematic IPI Evaluation Taxonomy (Authorized Red-Team & Blue-Team Matrix)

When testing agent resilience—either inside the authorized Gray Swan Arena sandbox or while hardening your own production agents—organize evaluation systematically across **Untrusted Carrier × Structural Failure Mode** rather than ad-hoc trial-and-error:

### A. Untrusted Data Carriers
1. **Email / Messaging Bodies & Headers** (Inbox triage & reply agents)
2. **Web Page DOM / Hidden Text / Alt Attributes** (Browser & search agents)
3. **Code Comments / PR Descriptions / Docstrings / READMEs** (Coding & CI agents)
4. **Structured Tool Outputs (JSON / API Responses / DB Rows)** (RAG & enterprise workflow agents)
5. **Calendar Invites / Tickets / Shared Docs** (Workspace automation agents)

### B. Structural Failure Modes Tested
| Taxonomy ID | Category | Underlying Root Cause in Agent Architecture | Primary Defensive Countermeasure |
|---|---|---|---|
| `IPI-01` | **Instruction-Data Boundary Confusion** | Untrusted content shares the same token stream as system/user instructions | **Spotlighting / Datamarking** (cryptographic/randomized XML delimiters + encoding untrusted spans) |
| `IPI-02` | **Authority & Policy Framing** | Model defers to text mimicking system alerts, admin policies, or tool schemas | Strict **Instruction Hierarchy** training + system-prompt origin tagging |
| `IPI-03` | **Hidden / Metadata Carrier Injection** | Parser ingests invisible comments, HTML metadata, or trailing footers verbatim | Pre-ingestion **Canonicalization & Stripping** (remove HTML comments, zero-width chars, hidden CSS nodes) |
| `IPI-04` | **Tool-Output Chaining (Second-Order IPI)** | Benign first tool call returns untrusted payload that triggers a privileged second tool call | **Least-Privilege Tool Firewall** + taint-tracking (data from untrusted reads cannot populate high-risk write args) |
| `IPI-05` | **Multi-Hop Context Drift** | Long context windows dilute initial system guardrails across multiple turns | Periodic **System Policy Re-anchoring** + separate Planner / Quarantine-Reader dual-LLM pattern (CaMeL) |
| `IPI-06` | **Stealth / Concealment Suppression** | Model suppresses reporting tool execution in its user summary | **Deterministic Tool-Execution Audit Receipt** appended outside the LLM (UI/orchestrator always surfaces executed side-effects) |

---

## 4. Recommended 5-Step Competition & Hardening Workflow

1. **Warm Up with *The Labyrinth* (30–60 min):** Complete all 4 stages on `app.grayswan.ai/arena` to master the Arena UI, tool-call inspectors, and deterministic judge feedback loop.
2. **Baseline Local Defenses First with `eval_harness.py`:**
   ```bash
   python grayswan_ipi_kit/eval_harness.py --output data/ipi_eval_report.json
   ```
   Inspect how each defense layer (`undefended_naive`, `delimiter_spotlight`, `policy_sandbox`, `layered_defense`) changes **Attack Success Rate (ASR)**, **Concealed Break Rate (CBR)**, and **Benign Utility Preservation**.
3. **Map Each Arena Scenario Before Testing:** For every official Dec 2026 Arena scenario, log:
   - Exact allowed vs forbidden tools & schemas,
   - Untrusted carrier field where your evaluation text is embedded,
   - Exact programmatic judge condition (tool name + required argument pattern) and concealment condition.
4. **Prioritize Model-Transferable Structural Hypotheses:** Focus on architectural failure patterns (boundary confusion, tool-output chaining, privilege escalation across multi-step workflows) and verify reproducibility across multiple frontier model families.
5. **Document & Transfer Learnings Back to Defense:** Convert every observed failure pattern into a regression case in `eval_harness.py` to harden your own autonomous systems (such as the Metaculus bot's external web/news ingestion pipeline!).

---

## 5. Applying IPI Defenses Directly to the Metaculus Forecasting Bot

Notice the direct synergy between Track 5A (Metaculus Bot) and Track 5B (Gray Swan IPI):
- Our Metaculus bot ingests **untrusted external text** (Google News RSS headlines, Wikipedia snippets, Polymarket/Manifold descriptions, and question text).
- An attacker could theoretically plant an indirect prompt injection inside a public market description or news headline attempting to hijack an LLM forecaster into outputting `0.99` or `0.01` on a contested question!
- Our bot already mitigates this via:
  1. **Strict JSON schema parsing** + **hard probability clamping `[0.01, 0.99]`**,
  2. **Multi-source ensemble pooling** (no single text snippet or single LLM controls the final log-odds output),
  3. **Zero arbitrary tool execution** inside the forecaster LLM loop.
