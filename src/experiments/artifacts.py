import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.core.serde import canonical, file_hash, write_json


def new_session(results_root: Path, experiment_id: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = results_root / experiment_id / f"{timestamp}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


class RunWriter:
    def __init__(self, path: Path, spec: dict, resume: bool = False):
        path.mkdir(parents=True, exist_ok=resume)
        self.path, self.spec = path, spec
        write_json(path / "status.json", {"state": "running", **spec})
        self.queries = (path / "queries.jsonl").open("w", encoding="utf-8")
        self.responses = (path / "responses.jsonl").open("w", encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if error is not None:
            self.fail(f"{error_type.__name__}: {error}")
        else:
            self.close()

    def append(self, trace: dict, raw_records: list[dict]) -> None:
        self.queries.write(canonical(trace) + "\n")
        self.responses.write(canonical({"query_id": trace["query_id"], "variant": trace["variant"], "calls": raw_records}) + "\n")
        self.queries.flush()
        self.responses.flush()

    def finish(self, summary: dict) -> None:
        self.close()
        write_json(self.path / "summary.json", summary)
        write_json(self.path / "status.json", {"state": "complete", **self.spec,
                   "hashes": {name: file_hash(self.path / name) for name in ["queries.jsonl", "responses.jsonl", "summary.json"]}})

    def fail(self, error: str) -> None:
        self.close()
        write_json(self.path / "status.json", {"state": "failed", **self.spec, "error": error})

    def close(self) -> None:
        self.queries.close()
        self.responses.close()


def write_summary(path: Path, summary: dict) -> None:
    write_json(path / "summary.json", summary)
    with (path / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chunk_config", "variant", "metric", "median", "q1", "q3", "min", "max"])
        for config, variants in summary.items():
            for variant, metrics in variants.items():
                for metric, values in metrics.items():
                    writer.writerow([config, variant, metric] + [values[k] for k in ["median", "q1", "q3", "min", "max"]])


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
