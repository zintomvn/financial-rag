"""Fetch the measured dataset revision without relying on the legacy gitlink."""

import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "6d0168596983723ab819dae7dda8b6f3c3bcefda"


def prepare_dataset(root=ROOT):
    destination = root / "datasets/FinTMMBench"
    if not (destination / "QA.json").exists():
        if destination.exists() and any(destination.iterdir()):
            raise ValueError("Dataset directory is nonempty but incomplete; preserve it and inspect it before retrying")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # The measured snapshot was hashed from a CRLF checkout; pin that on every OS.
        subprocess.run(["git", "clone", "-c", "core.autocrlf=true", "https://github.com/lijunfeng99/FinTMMBench.git", str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", COMMIT], check=True)
    snapshot = json.loads((root / "results/financial-news-reranking-v1/20261213T095659Z-51a76390/prepared.json").read_text())
    for relative, key in (("data/News.json", "news_sha256"), ("QA.json", "qa_sha256")):
        actual = hashlib.sha256((destination / relative).read_bytes()).hexdigest()
        if actual != snapshot[key]:
            raise ValueError(f"Dataset hash differs from the measured snapshot: {relative}")
    print(f"Dataset hashes verified against measured revision {COMMIT}")


if __name__ == "__main__":
    prepare_dataset()
