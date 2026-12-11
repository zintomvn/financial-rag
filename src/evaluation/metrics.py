from collections.abc import Sequence


def document_metrics(ranking: Sequence[str], gold: set[str], candidates: Sequence[str], recall_k: Sequence[int], mrr_k: int) -> dict[str, float]:
    if not gold:
        raise ValueError("Cannot evaluate a query without relevance labels")
    unique = list(dict.fromkeys(ranking))
    result = {f"recall@{k}": len(gold.intersection(unique[:k])) / len(gold) for k in recall_k}
    result[f"mrr@{mrr_k}"] = next((1.0 / r for r, doc_id in enumerate(unique[:mrr_k], start=1) if doc_id in gold), 0.0)
    result["candidate_recall"] = len(gold.intersection(candidates)) / len(gold)
    return result
