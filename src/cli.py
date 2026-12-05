import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_version import git_info
from src.features import build_dataset
from src.model_store import save_model, write_manifest
from src.train import evaluate, train_final
from src.validation import validate_bars

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "nvda-direction"
MODEL_DIR = "models"
MIN_ROWS = 126  # 105 labeled rows + 20 warm-up + 1 unlabeled


def load_bars(path):
    """CSV -> list of dicts. The JSON round-trip makes volume a plain int."""
    df = pd.read_csv(path)
    bars = json.loads(df.to_json(orient="records"))
    for bar in bars:
        v = bar.get("volume")
        if isinstance(v, float) and v.is_integer():
            bar["volume"] = int(v)
    return bars


def make_factory(C):
    """Return a zero-argument function that builds an unfitted model."""
    def factory():
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=1000)
        )
    return factory


def verify_data(data_path):
    """Return the recorded md5, or exit if the data file doesn't match it."""
    dvc_path = Path(f"{data_path}.dvc")
    out = yaml.safe_load(dvc_path.read_text(encoding="utf-8"))["outs"][0]
    raw = Path(data_path).read_bytes()
    if out.get("hash") != "md5":  # 2.x-style record: CRLF was normalized
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.md5(raw).hexdigest() != out["md5"]:
        raise SystemExit("error: data file does not match its .dvc record")
    return out["md5"]


def verify_data_tag(tag, data_path, data_md5):
    """Exit unless the Git tag's .dvc file records the same data md5."""
    if shutil.which("git") is None:
        print(
            f"warning: git not available; skipping --data-tag check for '{tag}'. "
            "The data md5 was still verified against the .dvc file.",
            file=__import__("sys").stderr,
        )
        return
    spec = f"{tag}:{Path(data_path).as_posix()}.dvc"
    try:
        shown = subprocess.run(
            ["git", "show", spec], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"error: cannot read '{spec}' from git: {exc}")
    if yaml.safe_load(shown)["outs"][0]["md5"] != data_md5:
        raise SystemExit("error: --data-tag does not match the data used")

def train_command(args):
    git = git_info()  # capture before writing any output

    model_path = Path(MODEL_DIR, f"{args.version}.joblib")
    manifest_path = Path(MODEL_DIR, f"{args.version}.manifest.json")
    if model_path.exists() or manifest_path.exists():
        raise SystemExit(f"error: version '{args.version}' already exists")

    data_md5 = verify_data(args.data)
    if args.data_tag:
        verify_data_tag(args.data_tag, args.data, data_md5)

    clean, report = validate_bars(load_bars(args.data), min_rows=MIN_ROWS)
    if report["decision"] != "OK":
        raise SystemExit(f"error: data validation failed: {report}")

    factory = make_factory(args.C)
    X, y = build_dataset(clean)
    metrics = evaluate(factory, X, y)

    # train_final uses the default C: take its metadata, then refit with ours.
    _, meta = train_final(clean)
    model = factory()
    model.fit(X, y)

    try:
        path, sha = save_model(model, MODEL_DIR, args.version)
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=args.version) as run:
            run_id = run.info.run_id
            mlflow.log_params({
                "version": args.version,
                "C": args.C,
                "n_rows": len(clean),
                "trained_through": meta["trained_through"],
                "features": ",".join(X.columns),
                "data_md5": data_md5,
            })
            mlflow.log_metrics(metrics)
            mlflow.set_tags({
                "git_commit": str(git["commit"]),
                "git_dirty": str(git["dirty"]),
                "dvc_md5": data_md5,
                "model_sha256": sha,
            })
            manifest = {
                "version": args.version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "C": args.C,
                "model_path": Path(path).as_posix(),
                "sha256": sha,
                "data_md5": data_md5,
                "data_git_tag": args.data_tag,
                "git": git,
                "trained_through": meta["trained_through"],
                "n_train": len(X),
                "features": list(X.columns),
                "metrics": metrics,
                "validation": report,
                "sklearn_version": sklearn.__version__,
            }
            write_manifest(str(manifest_path), manifest)
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(manifest_path))
    except BaseException:
        # Remove partial outputs so this version can be retried.
        model_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise

    print("run_id:", run_id)


def main():
    parser = argparse.ArgumentParser(prog="src.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train, evaluate and log a model")
    t.add_argument("--data", default="data/nvda.csv")
    t.add_argument("--version", required=True)
    t.add_argument("--C", type=float, default=0.01)
    t.add_argument("--data-tag", help="Git tag of the data snapshot")
    args = parser.parse_args()
    if args.C <= 0:
        parser.error("--C must be greater than 0")
    if args.command == "train":
        train_command(args)


if __name__ == "__main__":
    main()
