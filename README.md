# NVDA Market Intelligence

A self-operating service that estimates, after each completed NVDA trading session, the
probability that the next session closes higher. It is a simulated research service: no
trading, no real money, and nothing here is investment advice.

Output per event: `probability_up` in [0, 1] and `direction` (UP if probability_up > 0.5,
otherwise DOWN), submitted to the instructor API with the model hash, data hash, training
cutoff and a drift flag.

## Quick start

Requires Docker, Git and DVC (`pip install dvc`).

```bash
git clone <REPO_URL> && cd nvda-<ROLL_NO>
cp .env.example .env            # fill in ROLL_NO; defaults run offline mode
dvc pull                        # restores data/nvda.csv (cache is packaged in dvc-storage/)
docker compose up --build -d
curl localhost:8000/health
curl localhost:8000/ready
```

Stop with `docker compose down` (named volumes are kept).

### Modes

| `DATA_MODE`         | Behaviour                                                                                                                                                                                                                              |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `offline` (default) | Uses only the local CSV at `DATASET_PATH`. Never contacts the instructor API. Needs no credentials.                                                                                                                                    |
| `replay`            | The agent starts with the service, polls `MARKET_API_URL` (GET only), and submits one decision per OPEN event. Requires `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`; missing values are rejected with a clear error. |

Switching mode is a change to `.env` only; the start command is identical. All keys are
documented in `.env.example`. Secrets live in `.env`, which is git-ignored.

## Test and train

```bash
make test      # pytest suite
make train     # trains from the local CSV, logs to MLflow, writes a model manifest
```

<FILL: confirm both targets exist in the Makefile, and note whether they run inside the container>

## API (port 8000)

| Endpoint                 | Purpose                                                                     |
| ------------------------ | --------------------------------------------------------------------------- |
| `GET /health`            | Process alive: `{status, roll_no}`                                          |
| `GET /ready`             | 200 only when a model is loaded; `{ready, model_version}`                   |
| `GET /prediction/latest` | Last attempted prediction envelope, 404 before the first                    |
| `GET /metrics`           | Prometheus exposition (`nvda_*` metrics)                                    |
| `GET /agent/status`      | Agent state, last event and action, model version, drift flag, last receipt |

## Architecture

```
instructor API --(poll)--> agent --> validate --> drift check --> predict --> submit
                              |                       |
                              |                       +--> retrain --> gate --> promote / reject
                              +--> evidence/ (JSONL traces, receipts, snapshots)
service (FastAPI) serves /health /ready /metrics /agent/status from the same process
```

Source layout: `src/validation.py` (data rules), `src/features.py`, `src/labels.py`,
`src/train.py` (walk-forward evaluation, final fit), `src/model_store.py` (artifact hashing),
`src/api.py` (endpoints and metrics), `src/agent.py` (event loop, drift, retrain, promotion),
`src/agent_io.py` (durable decisions, idempotent submission, evidence outbox).

### Data and versioning

`data/nvda.csv` is tracked with DVC (`data/nvda.csv.dvc`); the DVC cache is packaged in
`dvc-storage/` so `dvc pull` works from a fresh clone. <FILL: name the two snapshot commits
and their md5 values from `git log -- data/nvda.csv.dvc`>.

### Model

Standardised logistic regression (C = 0.01) on features built only from information
available at each close. Evaluation is chronological (walk-forward) and compared with a
historical-UP-rate baseline using Brier score. <FILL: paste the walk-forward Brier,
accuracy and baseline from `evidence/mlflow_runs.json` for the deployed model>. Each model
has an MLflow run, a manifest (`models/<version>.manifest.json`) with file hash, training
cutoff and data hash, and a pointer file `models/current.json` naming the serving version.

### Agent behaviour

For each OPEN event the agent fetches the snapshot, checks that session, event and as-of
date match, validates the bars, checks drift, predicts and submits. One decision is
persisted per event before sending, so a restart or retry resubmits the identical payload
and never makes a second decision. Unsafe data produces an explicit abstention
(`INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`), never an invented value.
Malformed data is treated as a data-quality event, not as drift.

### Drift, retraining and promotion (fixed in code, not configurable)

| Item              | Rule                                                                                                                                                                         |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data drift        | KS test on `ret_1`, `range_pct`, `vol_ratio_20`: newest 40 rows vs up to 500 older rows; flagged at KS statistic ≥ 0.30 and p < 0.01                                         |
| Performance drift | Mean Brier of the last 30 matured predictions of the serving model > 0.30                                                                                                    |
| Trigger           | Each new alert kind (data, performance) starts one retrain; a continuing alert does not start another                                                                        |
| Blocked           | Fewer than 300 labeled rows: attempt recorded as `TRAIN/BLOCKED`, retried automatically on later events                                                                      |
| Gate              | Candidate is fitted without the newest 60 labeled rows and scored on them; it must beat the incumbent's Brier by at least 0.001 and not be worse than the base-rate baseline |
| Promotion         | The gated model itself is activated, then confirmed as serving; if reloading fails the previous pointer is restored                                                          |
| Rejection         | The incumbent keeps serving; the rejection and gate numbers are recorded                                                                                                     |

Trade-off: the newest 60 labeled rows are used for the gate, so a promoted model is never
fitted on them. Rationale for every threshold is in `DECISIONS.md`.

### Evidence

Under `EVIDENCE_PATH` (a named volume): `agent_events.jsonl` (decision trace),
`predictions.jsonl` (every submission attempt), `agent_receipts.jsonl` (central evidence
receipts), `snapshots/` (original received data), `outbox/` (pending evidence), and
`agent_state.json`. Exported runs for submission are in `evidence/`.

### Monitoring

<FILL after phase 12: Prometheus, Grafana and Alertmanager services, dashboard name,
alert rules, and where the redacted Slack delivery evidence is stored>

## Limitations

- Next-day direction is close to a coin flip. Expect probabilities near 0.5 and modest or
  no skill over the baseline; nothing here guarantees returns.
- The KS test assumes independent observations, but volatility clusters, so false drift
  alarms are likely on real data. The quality gate, not the alarm, protects the serving model.
- A 60-row gate is noisy: it can reject a genuinely better candidate or pass a lucky one.
- During replay only the visible snapshot (up to `BARS_LIMIT` rows) is available, which
  limits training data and the drift reference window.
- Forecasts depend on the supplied adjusted price series; an undocumented adjustment
  change would look like drift.
- Replay-mode behaviour against the real instructor API was tested only against local
  fixtures and a student-built mock. <FILL: mock location, or remove this line if none>

## Repository checklist

`PLAN.md`, `DECISIONS.md`, `compose.yaml`, `Dockerfile`, `.env.example`, `.github/workflows/`,
`.dvc/` and `data/nvda.csv.dvc`, `src/`, `tests/`, `challenge.md`, `monitoring/`,
`evidence/`, `prompts.jsonl`, `submission.json`.
