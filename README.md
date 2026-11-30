# Pulse

A 15-minute market-positioning intelligence and quantitative trading research
platform. Research-first, production-engineered, local-first, $0 incremental
spend.

> **Status: proposed specification under construction (M0 of 6).**
> No model exists. No performance has been measured. Every number in this
> document is a design parameter or a target, never a result. This is a research
> and engineering project, not an investment recommendation.

---

## The hypothesis

Pulse measures **revealed financial positioning** — observed options
activity, displayed liquidity, and estimated signed flow — rather than
historical price patterns, and asks a question that can come back "no":

> Does observable positioning improve 15-minute directional forecasts and
> cost-adjusted outcomes versus simple baselines?

A negative or inconclusive answer is a valid outcome and will be published as
one. The project's contribution is the feature representation, the group-time
validation protocol, the coverage-aware index, the decision engine, and the
empirical comparison — not a novel ML algorithm and not proprietary alpha.

## What it does

| | |
| --- | --- |
| **Ranks** | Covered equities by observed options activity, displayed liquidity, and estimated signed flow, with venue, interval and units shown. Popularity is ranked *separately* from directional edge. |
| **Forecasts** | At each eligible minute: direction (UP/DOWN/FLAT), expected 15-minute return, expected exit price, and an uncertainty interval with stated coverage. |
| **Decides** | BUY / SHORT / HOLD research signals with the opposing exit action 15 minutes later, gated on expected net return after estimated costs. |
| **Records** | Immutable predictions, eventual labels, simulated fills, errors, provenance, and model/data versions in an auditable ledger. |
| **Reports** | Confusion matrices, per-class precision/recall/F1, calibration curves, regression errors, cost-adjusted P&L, and operational metrics. |
| **Fails closed** | Blocks actionable signals on missing, stale or unsupported data; labels historical replay, delayed feeds and paper mode explicitly. |

### What it does not do

No claim to observe unique market participants, private brokerage orders,
hidden liquidity, or the whole market. No options execution, no leverage, no
automatic real-money trading, no social-media NLP, and no fundamental or
technical indicators in the primary model. Regular-session US equities only.
Real-money execution is gated behind evidence it has not earned.

---

## Architecture

Two paths over one set of versioned feature definitions: a batch research path
over immutable files, and a replay/live streaming path. Both call the same
feature and inference code to limit training-serving skew.

```
provider ──▶ Go ingest ──▶ Kafka (raw) ──▶ Spark event-time ──▶ feature topic
 adapter      adapter                        windows + as-of       + Redis store
                                             joins + masks              │
                                                                       ▼
   UI ◀── FastAPI + ledger ◀── policy engine ◀── Python model service (MLflow)
                  ▲
                  └── outcomes: future eligible price observations, joined by
                      prediction_id

   batch research path: immutable Parquet ──▶ DuckDB / dbt ──▶ training,
   evaluation, backtest  (consumes files independently of the stream)
```

| Layer | Technology | Responsibility |
| --- | --- | --- |
| Ingestion | **Go**, optional **Rust/C++** binary parser | Provider adapters, concurrent REST/websocket/file workers, backoff, rate limits, schema validation, event/receive/available timestamps |
| Event bus | **Kafka** | Partitioned by `security_id`; per-channel ordering; separate raw, feature, signal, outcome and dead-letter topics |
| Stream compute | **Spark** (Structured Streaming) | Event-time windows, as-of joins, watermarking, quality masks, keyed state, checkpointing, deterministic replay |
| Storage | **Parquet + DuckDB**, **MinIO**/filesystem, **PostgreSQL**, **Redis** | Local research tables; immutable raw and artifacts; metadata, forecasts and trades; latest-feature cache |
| Orchestration | **Airflow**, **dbt Core** | Acquisition, feature snapshots, training, evaluation, backfills; SQL transforms and tests with window functions for causal rolling aggregates |
| ML and serving | **Python**, **scikit-learn**, **XGBoost**, **Optuna**, **MLflow**, optional **PyTorch**, **FastAPI** | Training, tuning, tracking; inference service and prediction ledger; registry pins feature and model versions |
| Product | **TypeScript + React**, WebSockets/SSE | Rankings, stock detail, research tab, ledger tab, ops tab |
| Infrastructure | **Docker Compose**, local **Kubernetes** (kind/k3d), **Terraform** (local resources), **Jenkins**, Bash/PowerShell | Reproducible local deployment and CI |
| Observability | **OpenTelemetry**, **Prometheus**, **Grafana** | Traces, metrics, dashboards, structured logs with correlation IDs |

Snowflake, BigQuery, Azure and GCP are future substitutions, not requirements.
Nothing chargeable is added to meet the $0 constraint.

### Proposed service objectives (targets, not achievements)

At 20-symbol scope: p95 feature-to-signal latency ≤ 2 s and p99 ≤ 5 s excluding
provider delay; 99% of eligible minute decisions within 5 s of feature
readiness; benchmarked at 1×, 10× and 100× replay with measured limits
documented. Staleness is marked against a pre-registered, feed-specific TTL. A
15-minute delayed options feed is never treated as live-equivalent.

---

## Research design

### Data, and the honesty constraint

Target research window is 27 Nov 2021 – 26 Nov 2026, counting actual eligible
sessions only. Candidate sources are public or authorized feeds; several are
known to fall short of five years (Alpaca options history begins Feb 2024; one
IEX minute-bar library begins March 2022). The exact available end date and the
common history across sources are **locked before modeling and disclosed as
measured**, never represented as five years.

Every source passes a coverage manifest first: per source, instrument, date,
event type and field — first/last timestamp, expected versus observed
sessions and minutes, duplicate rate, missingness, quote delay, venue,
corporate actions, licensing and storage cost. Gate: at least 95% usable
eligible symbol-minutes in the chosen feature tier, with exclusions logged by
reason. If synchronized options and book data cannot be obtained, the project
runs a shorter options study and a separate longer equity-only study and reports
both honestly. Synthetic events test infrastructure only — never accuracy or
returns.

### Point-in-time assembly

Raw data is immutable; corrections live in separate views. Joins are backward
as-of on `security_id` plus `available_ts ≤ decision_ts`, with no forward-fill
beyond a defined TTL. Open interest becomes usable when published, not at the
prior close. Current chain membership and revised fields never enter a
reconstruction of a past prediction.

### Leakage prevention: two orthogonal constraints

A random row split is prohibited. The strict primary experiment separates both
**time** and **similarity groups**.

| Stage | Train (groups A) | Validation (groups B) | Test (groups C) |
| --- | --- | --- | --- |
| Years 1–3 | FIT | excluded | excluded |
| Year 4 | optional known-stock audit | TUNE / CALIBRATE | excluded |
| Year 5 | separate known-stock test\* | excluded from strict test | **LOCKED FINAL TEST** |

\*Pre-registered secondary experiment, evaluated once, never tuned on.

Groups are frozen before outcomes are inspected. Hard links (same issuer, share
classes, ADR equivalents, successor mappings, same-underlying derivatives) are
never broken to balance sample counts. Soft links (documented industry plus
strong co-movement, candidate threshold |ρ| ≥ 0.80, pre-registered) are
estimated only from a pre-split calibration period or training-only history.
Connected components are indivisible and allocated whole, targeting ~60/20/20.

Labels whose interval `[decision_ts, decision_ts + 15 min]` touch a split
boundary are purged, with a 15-minute-or-longer embargo for settlement and
overlap. Splitting happens before resampling, imputation, feature selection,
scaling, target encoding and tuning. Automated assertions cover group exclusion,
time boundaries, as-of integrity, feature lineage, duplicate contamination and
fit isolation, plus a future-mutation test: changing future rows must not change
earlier features.

Two distinct estimands are reported separately — strict group-time
(unseen-group future generalization) and time-only (future performance on
already monitored names). Group separation does not remove shared market
regimes, and the report says so.

### Features and the Market Positioning Index

Causal features over 1, 5, 15, 30 and 60-minute trailing windows: put/call
volume ratio, option activity imbalance, signed option flow, book imbalance,
signed equity flow with an explicit unknown fraction, unusual-activity z-scores
against prior comparable time-of-day sessions, positioning momentum, contract
structure, and liquidity dynamics.

The MPI layer combines normalized families with an availability/quality mask and
learned, regularized weights: `MPI = Σ[m_j w_j f_j] / (Σ[m_j |w_j|] + ε)`.
Family coverage is itself a feature, and low coverage gates the signal. Fixed
equal weights, learned weights and regime-conditioned weights are compared as
ablations.

No price momentum, OHLC returns or technical indicators in the primary model.
Current price is used only for moneyness, notional normalization, label
construction and converting a forecast return into an exit price; exceptions are
logged and compared against a stricter volume-only variant.

### Targets, models, evaluation

Label: `r(t,15) = [P(t+15) − P(t)] / P(t)` on a consistent reference price
definition (midpoint preferred, flagged fallbacks), excluding halts, invalid
observations and windows crossing session close. Classes UP/DOWN/FLAT about a
pre-registered band δ fixed on training data.

Models run from baselines upward: majority/prior/zero-return, logistic and
ridge, random forest and XGBoost as the initial primary pair, optional
LightGBM/CatBoost and GRU/LSTM, then the MPI ensemble — a constrained
nonnegative stacking combiner over chronological out-of-fold predictions, with
multiclass calibration and quantile or residual-based intervals fit on
validation only.

Reported: confusion matrices with class support, per-class and macro
precision/recall/F1, ROC-AUC and PR-AUC with prevalence, MCC, multiclass Brier,
log loss, reliability diagrams, MAE/RMSE/R² against a zero-return baseline,
pinball loss, and realized interval coverage — all with session block-bootstrap
confidence intervals. Tuning is Optuna with seeded trials logged to MLflow,
optimizing macro F1 or log loss and MAE inside development folds; trading policy
is evaluated separately on validation.

---

## Trading simulation

Expected net return is `E(r) − C_long` for a long and `−E(r) − C_short` for a
short, with costs estimated from observable spread, slippage, commissions and
applicable borrow. Thresholds and buffers are validation-selected and frozen.
BUY enters at the next eligible executable ask and exits 15 minutes after the
entry fill; SHORT requires supported borrow eligibility; HOLD covers
insufficient edge, high uncertainty, stale data, capacity, halts or unknown
costs. One active position per stock, with configurable portfolio exposure,
notional caps, daily loss limit and kill switch.

The backtest is chronological and event-driven: prices become available only
after the decision, with quote side, partial fills, delays and liquidity
constraints modelled, and a documented next-bar approximation plus conservative
cost scenarios where only bars exist. Fills are never fabricated and executable
performance is never claimed from bar data. Reports cover net P&L, cumulative
net return, trade count, coverage, win rate, profit factor, turnover,
Sharpe/Sortino with a documented risk-free convention, maximum drawdown,
exposure and cost sensitivity, against no-trade, simple-positioning and
matched-frequency baselines.

---

## Experiments and promotion gates

E0 baselines · E1 price-only technical baseline · E2 put/call only · E3 verified
options positioning · E4 equity flow and displayed liquidity · E5 options plus
order flow on identical coverage · E6 MPI and calibrated ensemble with quality
masks · E7 positioning plus prices for incremental information. Compared on
identical timestamps, groups, labels and coverage where possible; common-sample
and full-available results reported separately; all experiments reported,
including failures.

| Gate | Pass criteria (proposed) |
| --- | --- |
| Research valid | Coverage manifest passes; split, group and as-of assertions pass; metrics regenerate from saved predictions; final test untouched until lock |
| Candidate edge | Out-of-sample metrics exceed registered baselines with confidence intervals; positive simulated net P&L survives higher-cost sensitivity |
| Paper eligible | Authorized real-time data suitable for a 15-minute horizon, matching feature semantics, latency checks, risk limits, no critical open bugs |
| Live review only | 30–60 days of paper observation, sufficient fills and regimes, acceptable drawdown, reproducible net edge, independent review and explicit approval |

No model is promoted on high training accuracy or one profitable period.

---

## Decisions taken

| # | Decision | Why |
| --- | --- | --- |
| 1 | Research core (M0–M3) before infrastructure (M4–M5) | Distributed plumbing around a nonexistent edge is wasted work |
| 2 | Exchange calendar loaded from an authoritative source, never hardcoded | A wrong holiday date silently corrupts every expected-vs-observed count |
| 3 | Zero activity is distinguished from missing data; absent values stay null | Coercing null to zero invents observations the feed never made |
| 4 | Until a feed-status column exists, gaps bracketed by observed minutes count as zero-activity, gaps outside the observed span as missing | A positional rule is checkable by hand; a guessed one is not |
| 5 | No arithmetic mixing option contracts with equity shares | Different units, intervals and venues; shown side by side instead |
| 6 | Group × time split with whole indivisible components; hard links never broken | Related securities make validation look better than it is |
| 7 | Final test sealed and evaluated once; redesign after results means a new untouched future window, original report retained | The alternative is test-set tuning with extra steps |
| 8 | Feature families that fail the audit downgrade the tier rather than being substituted | Silent substitution changes the hypothesis without saying so |
| 9 | Book state comes from price-aggregated venue snapshots parsed in the Go ingest layer; no order-level reconstruction | A price-aggregated feed cannot separate cancellation from execution, so order counts and cancellation features stay out of the primary tier rather than being inferred |
| 10 | At-least-once ingestion with idempotent writes; no end-to-end exactly-once claim | Exactly-once is not claimed without proof |
| 11 | One set of versioned feature definitions for batch and stream | Training-serving skew is otherwise invisible until it is expensive |
| 12 | Fail closed: a negative result ships as a result | The hypothesis is only falsifiable if "no" is publishable |
| 13 | The event contract is declared once in Python and JSON Schema is generated from it | Go adapters, dbt tests and the client consume the generated copy, so a hand-maintained duplicate cannot drift |
| 14 | One reference price definition across a label window; a midpoint at t paired with a trade print at t+15 is excluded, not blended | Mixing definitions puts the spread into the return and calls it signal |
| 15 | Label band, horizon and freshness TTLs pre-registered in `configs/label_spec.yaml` and stamped on every row | A band chosen after seeing scores is a tuned label |

Working practice: build in small batches of roughly 10% of a phase, with a
commit and passing tests after each batch.

---

## Repository layout

```
pulse/
  apps/web               TypeScript React dashboard
  services/ingest        Go provider adapters
  services/inference     FastAPI model service and prediction ledger
  services/policy        Decision engine
  pipelines/spark        Event-time windows, as-of joins, quality masks
  orchestration/airflow  Acquisition, training, evaluation, backfill DAGs
  warehouse/dbt          dbt Core transforms and tests
  research/features      Feature definitions, coverage audit, label builder
  research/models        Baselines, XGBoost, MPI ensemble, calibration
  research/evaluation    Metrics, confusion matrices, reports
  backtest               Event-driven simulation and cost models
  schemas                Canonical event and prediction contracts
  tests                  Unit, leakage, integration, replay, load
  infra/compose|k8s|terraform
  scripts  docs  configs  data
```

Large data stays outside Git; only permitted aggregates or synthetic fixtures
are published.

## Roadmap

| Milestone | Scope | State |
| --- | --- | --- |
| M0 / wk 1 | Data and license audit, coverage manifest, provider proof of concept, universe and group registry | **in progress** |
| M1 / wk 1–2 | Canonical event schema, causal features, label builder, group-time manifest, leakage tests | planned |
| M2 / wk 3–4 | Baselines, MPI, classifier and regressor, tuning, calibration, MLflow, frozen candidate | planned |
| M3 / wk 4–5 | Event-driven backtest, costs, portfolio constraints, final test report | planned |
| M4 / wk 5–6 | Go/Kafka/Spark replay pipeline, storage, API, dashboard, batch/stream parity | planned |
| M5 / wk 7–8 | Local Kubernetes/Terraform, Jenkins, monitoring, fault and load tests, runbooks, benchmarks | planned |
| M6 / future | Paper trading if eligible; paid feed evaluation only if independently justified | gated |

## Getting started

Only the M0 path runs today.

```bash
# 1. Session calendar from an authoritative source (needs network).
pip install pandas pandas_market_calendars
python3 scripts/build_calendar.py --start 2021-11-27 --end 2026-11-26

# 2. Land probe data under the convention path:
#    data/raw/<source>/<event_type>/<symbol>/<session_date>.{csv,parquet}
#    Required column: event_ts (UTC). Strongly wanted: available_ts.

# 3. Audit coverage.
python3 research/features/coverage_audit.py \
  --raw-root data/raw \
  --calendar configs/exchange_calendar.csv \
  --out-dir data/manifests \
  --dedup-key source_id,sequence \
  --fields price,quantity,bid_size,ask_size,call_volume,put_volume

# 4. Verify against hand-calculated fixtures.
pip install -r requirements-dev.txt
pytest
```

Regenerate the JSON Schema artifacts after any change to the event contract:

```bash
python3 schemas/event_contract.py --export schemas/json
```

Outputs: `coverage_manifest.csv`, `coverage_summary.csv`,
`coverage_exclusions.csv` in `data/manifests/`.

**M0 exit decision:** tier A passing the 95% gate proceeds to M1; short or
indicative options coverage downgrades the tier and splits the work into two
studies with restated windows; no source passing stops the project and the
negative finding goes into the data card.

## Definition of done

A clean checkout reproduces the verified dataset subset, trains and evaluates
through one documented workflow, replays observations, produces auditable
forecasts, and computes outcome metrics. All quality and leakage tests pass.
Results and limitations are explicit. Research success does not require a
profitable strategy; live promotion requires evidence this project does not yet
have.

## Sources and licensing

Candidate data sources and their known limits are registered in
`configs/data_sources.yaml`; open-source reuse candidates are pinned by commit
with attribution and license obligations preserved. No license has been
independently cleared and no external repository has been integrated at
specification stage.

---

*Research and engineering specification. Not investment advice. No guarantee of
predictive or financial success.*
