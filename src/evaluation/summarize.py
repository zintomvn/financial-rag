from collections import defaultdict
from statistics import fmean


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot summarize empty measurements")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def spread(values: list[float]) -> dict[str, float]:
    return {"median": percentile(values, 50), "q1": percentile(values, 25), "q3": percentile(values, 75),
            "min": min(values), "max": max(values)}


def summarize_run(records: list[dict]) -> dict[str, dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["variant"]].append(record)
    result = {}
    for variant, items in grouped.items():
        metric_names = items[0]["metrics"].keys()
        result[variant] = {name: fmean(item["metrics"][name] for item in items) for name in metric_names}
        result[variant].update({"p50_ms": percentile([i["timing"]["total_ms"] for i in items], 50),
                                "p95_ms": percentile([i["timing"]["total_ms"] for i in items], 95), "query_count": len(items)})
    if "E0" in result:
        for variant, metrics in result.items():
            metrics["delta_p95_ms"] = metrics["p95_ms"] - result["E0"]["p95_ms"]
    return result


def summarize_runs(run_summaries: list[dict]) -> dict:
    variants = run_summaries[0].keys()
    return {v: {metric: spread([run[v][metric] for run in run_summaries]) for metric in run_summaries[0][v] if metric != "query_count"} for v in variants}
