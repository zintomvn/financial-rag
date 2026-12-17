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
HEADER = ("Comparison / variant | Recall@5 median [IQR] | MRR@10 median [IQR]"
          " | p95 ms median [IQR] | paired delta p95 ms median [IQR]")


def verify_session(session: Path) -> dict:
    verified = replay(session)
    manifest = read_json(session / "manifest.json")
    if manifest["runs"] != 5:
        raise ValueError("Published study requires five runs")
    result = {
        "session": session.name, "manifest_sha256": file_hash(session / "manifest.json"),
        "queries": len(manifest["query_ids"]), "runs": manifest["runs"],
        "hosting_segments": len(manifest.get("hosting_segments", [])),
        "summary": verified["summary"],
    }
    if (session / "hardware.json").exists():
        hardware = read_json(session / "hardware.json")
        for name, expected in hardware["files_sha256"].items():
            if file_hash(session / "hardware" / name) != expected:
                raise ValueError(f"Hardware evidence hash mismatch: {name}")
        result["hardware"] = {key: hardware[key] for key in ("gpus", "usage_during_measurement")}
        result["hardware"]["service_memory_mib"] = {
            key: service["gpu_memory_added_mib"] for key, service in hardware["services"].items()}
    return result


def verify_study(root: Path = ROOT) -> dict:
    output = {"verification": "passed", "latency": "recorded_not_remeasured", "comparisons": {}}
    query_ids = None
    results = root / "results" / "financial-news-reranking-v1"
    for name, session_id in SESSIONS.items():
        manifest = read_json(results / session_id / "manifest.json")
        if manifest["runs"] != 5 or len(manifest["query_ids"]) != 200:
            raise ValueError("Published study requires five runs of 200 questions")
        if query_ids is not None and manifest["query_ids"] != query_ids:
            raise ValueError("Published comparisons use different query subsets")
        query_ids = manifest["query_ids"]
        output["comparisons"][name] = verify_session(results / session_id)
    live = root / "results" / "live-session.json"
    if live.exists():
        output["comparisons"]["live"] = verify_session(results / read_json(live)["session"])
    return output


def print_session(name: str, comparison: dict, header: bool = True) -> None:
    summary = comparison["summary"]["s1024-o200"]
    if header:
        print(HEADER)
    for variant, metrics in summary.items():
        cells = [f"{metrics[k]['median']:.6f} [{metrics[k]['q3'] - metrics[k]['q1']:.6f}]"
                 for k in ("recall@5", "mrr@10", "p95_ms", "delta_p95_ms")]
        print(f"{name} / {variant} | " + " | ".join(cells))
    baseline = summary["E0"]
    treatments = {variant: metrics for variant, metrics in summary.items() if variant != "E0"}
    for variant, treatment in treatments.items():
        label = name if len(treatments) == 1 else f"{name} {variant}"
        recall, mrr = (treatment[k]["median"] - baseline[k]["median"] for k in ("recall@5", "mrr@10"))
        print(f"{label} gain over its baseline | Recall@5 {recall * 100:+.3f} percentage points | MRR@10 {mrr:+.6f}"
              f" | candidate recall {baseline['candidate_recall']['median']:.6f}")
    for gpu, row in comparison.get("hardware", {}).get("usage_during_measurement", {}).items():
        print(f"{name} GPU {gpu} | peak memory held {row['peak_memory_mib']:.0f} MiB | {row['samples']} samples")
    for service, memory in comparison.get("hardware", {}).get("service_memory_mib", {}).items():
        print(f"{name} service {service} | GPU memory held after start {memory:.0f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "verification" / "study.json")
    args = parser.parse_args()
    result = verify_study()
    write_json(args.output, result)
    print("Verified the recorded sessions, five runs each. Latency is replayed, not remeasured.")
    for position, (name, comparison) in enumerate(result["comparisons"].items()):
        print_session(name, comparison, header=position == 0)
    print(json.dumps({"verification": result["verification"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
