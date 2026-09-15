"""Portable, verified data loading for the model-training scripts.

The built parquet files (features_X.parquet, targets_y.parquet,
dataset_full.parquet) are NOT committed to git -- they're large, fully
regenerable via `python -m src.build`, and this project moves between
machines by copying the data/processed/ folder over USB rather than by
pushing it through git. What IS committed is data/manifest.json: a sha256
+ row/col/byte-count fingerprint of each file. load_verified() checks the
on-disk file against that fingerprint before handing it back, so a
partial or wrong-version USB copy fails loudly and immediately instead of
silently training on stale or truncated data.

CLI (regenerate the manifest after rebuilding the parquet files):
    python -m src.data_io --version v1 --note "some description" \\
        features_X.parquet targets_y.parquet dataset_full.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import get_data_dir

MANIFEST_PATH = Path("data/manifest.json")
_CHUNK_SIZE = 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(files: list[str], version: str, note: str, data_dir: Path | None = None) -> dict:
    data_dir = data_dir or get_data_dir()
    entries = {}
    for name in files:
        path = data_dir / name
        df = pd.read_parquet(path)
        entries[name] = {
            "sha256": sha256(path),
            "rows": len(df),
            "cols": df.shape[1],
            "bytes": path.stat().st_size,
        }
    manifest = {
        "version": version,
        "created": date.today().isoformat(),
        "note": note,
        "files": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_verified(name: str, data_dir: Path | None = None) -> tuple[pd.DataFrame, str, str]:
    """Returns (dataframe, manifest_version, sha256_hash). Raises ValueError
    if the manifest is missing, doesn't mention `name`, the file itself is
    missing (USB copy not done), or the file's hash doesn't match what the
    manifest recorded (USB copy incomplete/corrupt, or a stale/wrong file).
    """
    data_dir = data_dir or get_data_dir()
    if not MANIFEST_PATH.exists():
        raise ValueError(f"{MANIFEST_PATH} bulunamadi. Once write_manifest() ile uretin.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if name not in manifest["files"]:
        raise ValueError(f"{name}, {MANIFEST_PATH} icinde kayitli degil.")
    expected_hash = manifest["files"][name]["sha256"]

    path = data_dir / name
    if not path.exists():
        raise ValueError(
            f"{path} bulunamadi. Veri klasorunu USB ile DATA_DIR'e kopyalayin "
            f"(beklenen dosya: {name}, sha256={expected_hash[:16]}...)."
        )
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"{name}: hash uyusmazligi (beklenen {expected_hash[:16]}..., bulunan "
            f"{actual_hash[:16]}...). Dosya eksik/bozuk kopyalanmis ya da yanlis surum olabilir."
        )
    df = pd.read_parquet(path)
    return df, manifest["version"], actual_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="Parquet filenames under DATA_DIR")
    parser.add_argument("--version", required=True)
    parser.add_argument("--note", required=True)
    args = parser.parse_args()

    manifest = write_manifest(args.files, args.version, args.note)
    for name, entry in manifest["files"].items():
        print(f"{name}: rows={entry['rows']} cols={entry['cols']} bytes={entry['bytes']} sha256={entry['sha256'][:16]}...")
    print(f"Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
