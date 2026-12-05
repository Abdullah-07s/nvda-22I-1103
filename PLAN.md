# PLAN

## Note on history

The initial commit (541e4cc, 11:03) added this file empty. This text was first
written around 12:15 on 2026-12-05, after phases 1-5. It is not backdated.

## Goal

A self-operating service that estimates P(NVDA closes higher next session),
submits it in replay mode, monitors itself and retrains on drift.

## Phases

| #   | Phase                                                  | Status                              | Evidence                           |
| --- | ------------------------------------------------------ | ----------------------------------- | ---------------------------------- |
| 1-2 | Environment, repo skeleton, Slack webhook test         | Done                                | 541e4cc                            |
| 3   | DVC snapshots data-v1 and data-v2                      | Done, storage fixed later           | tags, evidence/dvc_restore.txt     |
| 4-5 | Labels, hashing, validation, features, training, tests | Done                                | 9c08c89 to a94b843                 |
| 6   | MLflow training CLI, model manifests                   | Done; MLflow UI screenshots pending | models/, evidence/mlflow_runs.json |
| 7   | FastAPI endpoints and Prometheus metrics               | In progress                         | src/api.py                         |
| 8   | Dockerfile, compose.yaml, Makefile                     | To do                               |                                    |
| 9   | GitHub Actions: test, build, publish to GHCR           | To do                               |                                    |
| 10  | Agent loop, mock instructor API, durable logs          | To do                               |                                    |
| 11  | Drift, retraining, quality gate, promotion, fallback   | To do                               |                                    |
| 12  | Prometheus, Grafana, Alertmanager to Slack             | To do                               |                                    |
| 13  | Evidence, submission.json, challenge.md, README        | To do                               |                                    |

## Time boxes for the remaining work (estimate)

| Work                          | Minutes |
| ----------------------------- | ------- |
| Documents and retrain         | 15      |
| FastAPI                       | 20      |
| Docker and CI                 | 30      |
| Agent and mock API            | 40      |
| Drift and retraining          | 30      |
| Monitoring and Slack          | 25      |
| Final evidence and submission | 5       |

Kubernetes bonus: skipped for lack of time.

## Main risks

- Little time left for the agent and monitoring, which carry 30 marks.
- Weak model skill (see DECISIONS.md).
- Windows development, Linux containers: line endings and platform packages.

## Changes to the plan

- Added a DVC storage fix after a fresh clone on Linux could not pull the data.
- Added a clean-tree retrain after the first manifests recorded dirty: true.
