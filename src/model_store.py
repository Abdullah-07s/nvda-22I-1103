import hashlib
import json
from pathlib import Path

import joblib


def file_sha256(path):
    """Return the SHA-256 hex digest of the file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(model, directory, version):
    """joblib.dump to <directory>/<version>.joblib. Return (path, sha256)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{version}.joblib"
    joblib.dump(model, path)
    return str(path), file_sha256(path)


def load_model(path):
    """Load and return the model. Performs NO verification.
    The caller must compare file_sha256(path) with the manifest first.
    """
    return joblib.load(path)


def write_manifest(path, manifest):
    """Write the dict as pretty UTF-8 JSON with sorted keys."""
    # Serialize first, so a bad value can't leave a half-written file.
    text = json.dumps(
        manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")