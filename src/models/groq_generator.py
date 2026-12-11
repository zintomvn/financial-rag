import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from groq import Groq

from src.config import GenerationConfig, Settings
from src.core.entities import Answer, Candidate
from src.core.serde import canonical, digest, read_json, write_json


class BudgetLedger:
    def __init__(self, path: Path, config: GenerationConfig):
        self.path, self.config = path, config
        path.parent.mkdir(parents=True, exist_ok=True)

    def reserve(self, input_tokens: int, output_tokens: int) -> dict:
        config = self.config
        cost = (input_tokens * config.input_usd_per_million + output_tokens * config.output_usd_per_million) / 1_000_000
        state = read_json(self.path) if self.path.exists() else {"requests": 0, "reserved_tokens": 0, "reserved_usd": 0.0}
        updated = {
            "requests": state["requests"] + 1,
            "reserved_tokens": state["reserved_tokens"] + input_tokens + output_tokens,
            "reserved_usd": state["reserved_usd"] + cost,
        }
        if updated["requests"] > config.max_requests or updated["reserved_tokens"] > config.max_total_tokens or updated["reserved_usd"] > config.max_cost_usd:
            raise ValueError("Generation budget exhausted")
        write_json(self.path, updated)
        return updated


class GroqGenerator:
    def __init__(self, settings: Settings):
        self.settings, self.config = settings, settings.generation
        config = self.config
        if not config.enabled:
            raise ValueError("Enable generation explicitly before paid demo requests")
        prices = (config.input_usd_per_million, config.output_usd_per_million)
        if not config.pricing_verified_at or config.max_cost_usd is None or not math.isfinite(config.max_cost_usd) or config.max_cost_usd <= 0:
            raise ValueError("Set verified pricing and a positive USD cap before generation")
        if any(price is None or not math.isfinite(price) or price < 0 for price in prices):
            raise ValueError("Input and output prices must be finite and nonnegative")
        if min(config.max_requests, config.max_total_tokens, config.max_completion_tokens, config.context_documents, config.context_max_characters) < 1:
            raise ValueError("Generation limits must be positive")
        if config.token_overhead_reserve < 0:
            raise ValueError("Token overhead reserve must be nonnegative")

    def generate(self, query: str, context: Sequence[Candidate]) -> Answer:
        config = self.config
        snippets, included = [], set()
        remaining = config.context_max_characters
        for candidate in context[:config.context_documents]:
            snippet = f"[{candidate.doc_id}]\n{candidate.best_chunk.text}\n"
            if len(snippet) > remaining:
                break
            snippets.append(snippet)
            included.add(candidate.doc_id)
            remaining -= len(snippet)
        if not snippets:
            raise ValueError("No retrieved context fits the generation budget")
        messages = [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": f"Question: {query}\n\nContext:\n" + "\n".join(snippets)},
        ]
        request = {
            "model": config.model_id, "messages": messages, "temperature": config.temperature,
            "seed": config.seed, "max_completion_tokens": config.max_completion_tokens,
        }
        input_reserve = sum(len(message["content"].encode("utf-8")) + len(message["role"]) for message in messages) + config.token_overhead_reserve
        ledger = BudgetLedger(self.settings.work / "generation_budget.json", config)
        lock_path = self.settings.work / "generation.lock"
        lock = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            reservation = ledger.reserve(input_reserve, config.max_completion_tokens)
            record_path = self.settings.path(self.settings.measurement.results_root) / self.settings.experiment_id / "generation" / f"{uuid4().hex}.json"
            record = {
                "schema_version": 2, "state": "reserved", "request_hash": digest(request), "request": request,
                "included_doc_ids": sorted(included), "budget_reservation": reservation,
                "pricing_verified_at": config.pricing_verified_at,
                "prices": {"input": config.input_usd_per_million, "output": config.output_usd_per_million},
            }
            write_json(record_path, record)
            with Groq(api_key=os.environ[config.api_key_env], max_retries=0, timeout=config.timeout_seconds) as client:
                response = client.chat.completions.create(**request).model_dump(mode="json")
            record.update(state="response_received", response=response, response_hash=digest(response))
            write_json(record_path, record)
            text = response["choices"][0]["message"]["content"] or ""
            citations = tuple(dict.fromkeys(identifier for identifier in re.findall(r"\[([^\]]+)\]", text) if identifier in included))
            usage = response["usage"]
            answer = Answer(text, citations, config.model_id, usage["prompt_tokens"], usage["completion_tokens"], canonical(response))
            record.update(state="complete", answer=asdict(answer))
            write_json(record_path, record)
            print(f"Recorded generation response: {record_path}")
            return answer
        finally:
            os.close(lock)
            lock_path.unlink()
