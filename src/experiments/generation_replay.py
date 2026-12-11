import re
from dataclasses import asdict
from pathlib import Path

from src.core.entities import Answer
from src.core.serde import canonical, digest, read_json


def replay_generation(path: Path) -> dict:
    record = read_json(path)
    if record.get("schema_version") != 2 or record.get("state") != "complete":
        raise ValueError("Generation replay requires a complete schema-v2 record")
    if digest(record["request"]) != record["request_hash"] or digest(record["response"]) != record["response_hash"]:
        raise ValueError("Generation request or response hash mismatch")
    response = record["response"]
    text = response["choices"][0]["message"]["content"] or ""
    citations = tuple(dict.fromkeys(identifier for identifier in re.findall(r"\[([^\]]+)\]", text)
                                    if identifier in record["included_doc_ids"]))
    usage = response["usage"]
    expected = asdict(Answer(text, citations, record["request"]["model"], usage["prompt_tokens"], usage["completion_tokens"], canonical(response)))
    expected["cited_doc_ids"] = list(expected["cited_doc_ids"])
    if expected != record["answer"]:
        raise ValueError("Recorded answer differs from the raw response")
    return {"replay": "generation_response", "answer": expected, "response": response}
