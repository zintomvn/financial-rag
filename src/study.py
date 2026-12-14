"""Verify and print the published study using only the Python standard library."""

import argparse
import json
from pathlib import Path

from src.core.serde import file_hash, read_json, write_json
from src.experiments.replay import replay


ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {
    "bge": "20261213T095659Z-51a76390",
    "qwen": "20261213T154704Z-9a4fce92",
}


def verify_study(root: Path = ROOT) -> dict:
    output = {"verification": "passed", "latency": "recorded_not_remeasured", "comparisons": {}}
    query_ids = None
    for name, session_id in SESSIONS.items():
        session = root / "results" / "financial-news-reranking-v1" / session_id
        verified = replay(session)
        manifest = read_json(session / "manifest.json")
        if manifest["runs"] != 5 or len(manifest["query_ids"]) != 200:
            raise ValueError("Published study requires five runs of 200 questions")
        if query_ids is not None and manifest["query_ids"] != query_ids:
            raise ValueError("Published comparisons use different query subsets")
        query_ids = manifest["query_ids"]
        output["comparisons"][name] = {
            "session": session_id, "manifest_sha256": file_hash(session / "manifest.json"),
            "queries": len(query_ids), "runs": manifest["runs"],
            "hosting_segments": len(manifest.get("hosting_segments", [])),
            "summary": verified["summary"],
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "verification" / "study.json")
    args = parser.parse_args()
    result = verify_study()
    write_json(args.output, result)
    print("Verified both comparisons: 200 questions, five runs each. Latency is replayed, not remeasured.")
    print("Comparison / variant | Recall@5 median [IQR] | MRR@10 median [IQR] | p95 ms median [IQR]")
    for name, comparison in result["comparisons"].items():
        for variant, metrics in comparison["summary"]["s1024-o200"].items():
            cells = [f"{metrics[k]['median']:.6f} [{metrics[k]['q3'] - metrics[k]['q1']:.6f}]"
                     for k in ("recall@5", "mrr@10", "p95_ms")]
            print(f"{name} / {variant} | " + " | ".join(cells))
    print(json.dumps({"verification": result["verification"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
