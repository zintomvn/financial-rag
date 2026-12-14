import json
import random
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.config import Variant, load_settings
from src.core.entities import Candidate, Chunk, ChunkHit, Query, RetrievalResult, Timing
from src.core.serde import read_json, write_json
from src.experiments.replay import replay_run
from src.experiments.checkpoint import EvaluationPaused, load_pairs, select_queries, session_lock
from src.experiments.runner import ExperimentRunner, RunSpec, measure


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.session = Path(self.temp.name)
        self.queries = [Query(str(i), f"query {i}", "news") for i in range(5)]
        settings = SimpleNamespace(measurement=SimpleNamespace(runs=5, recall_k=[1], mrr_k=1))
        self.raw = []
        def drain():
            calls = self.raw[:]
            self.raw.clear()
            return calls
        clients = SimpleNamespace(drain=drain)
        store = SimpleNamespace(gold=lambda: {q.query_id: {"doc"} for q in self.queries})
        self.runner = ExperimentRunner(settings, clients, store, self.session, self.queries,
                                       [Variant("E0", None), Variant("E1", "bge")])
        self.spec = RunSpec(0, 42, "s1024-o200", ("E0", "E1"), tuple(q.query_id for q in self.queries))
        self.calls = []
        self.fail_at = None
        self.pause_at = None
        self.chunk = Chunk("chunk", "index", "doc", 0, 0, 1, "document")
        self.pipelines = {v: self.pipeline(v) for v in ("E0", "E1")}
        self.path = self.session / "runs/s1024-o200/run-00"

    def pipeline(self, variant):
        test = self
        class Pipeline:
            last_hits = [ChunkHit("chunk", "doc", 1.0)]
            def retrieve(self, query):
                test.calls.append((query.query_id, variant))
                if len(test.calls) == test.fail_at:
                    raise ConnectionError("host disconnected")
                if len(test.calls) == test.pause_at:
                    test.runner.stop_file.write_text("pause")
                test.raw.append({"model_key": "embedding", "route": "/v1/embeddings", "revision": "fixed",
                                 "request": {"model": "embedding", "input": ["Instruct: retrieve\nQuery:" + query.text],
                                             "normalize": True, "truncate_prompt_tokens": None},
                                 "response": {"model": "embedding"}})
                if variant == "E1":
                    test.raw.append({"model_key": "bge", "route": "/v1/rerank", "revision": "fixed",
                                     "request": {"model": "bge", "query": query.text, "documents": ["document"],
                                                 "top_n": 1, "truncate_prompt_tokens": None},
                                     "response": {"model": "bge", "results": [{"index": 0, "relevance_score": 1.0}]}})
                return RetrievalResult(query.query_id, (Candidate("doc", test.chunk, 1.0, 1),),
                                       ("doc",), None if variant == "E0" else (1.0,),
                                       Timing(1, 1, 1, 0 if variant == "E0" else 4, 3 if variant == "E0" else 7))
        return Pipeline()

    def run_measure(self):
        return self.runner.measure_run(self.spec, self.pipelines, "index")

    def test_sample_is_fixed_unique_and_independent_of_input_order(self):
        first = select_queries(self.queries, 3, 42)
        self.assertEqual(first, select_queries(list(reversed(self.queries)), 3, 42))
        self.assertEqual(len({q.query_id for q in first}), 3)
        for count in (0, -1, 6):
            with self.assertRaises(ValueError):
                select_queries(self.queries, count, 42)

    def test_mid_pair_disconnect_resumes_without_duplicates(self):
        self.fail_at = 4
        with self.assertRaises(ConnectionError):
            self.run_measure()
        self.assertEqual(len(list((self.path / "checkpoints").glob("*.json"))), 1)
        committed = read_json(self.path / "checkpoints/000000.json")
        self.fail_at = None
        self.raw.clear()
        self.calls.clear()
        # A killed writer may leave truncated derived logs. Authoritative pairs repair them.
        with (self.path / "queries.jsonl").open("a") as stream:
            stream.write('{broken')
        summary = self.run_measure()
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(committed, read_json(self.path / "checkpoints/000000.json"))
        rows = [json.loads(l) for l in (self.path / "queries.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({(r["query_id"], r["variant"]) for r in rows}), 10)
        self.assertEqual(summary["E1"]["query_count"], 5)
        self.assertEqual(read_json(self.path / "status.json")["state"], "complete")

    def test_stop_commits_current_pair_then_resumes(self):
        self.runner.stop_file = self.session / "stop"
        self.pause_at = 1
        with self.assertRaises(EvaluationPaused):
            self.run_measure()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(list((self.path / "checkpoints").glob("*.json"))), 1)
        self.runner.stop_file.unlink()
        self.pause_at = None
        self.calls.clear()
        self.run_measure()
        self.assertEqual(len(self.calls), 8)

    def test_crash_after_atomic_pair_before_jsonl_append_is_recoverable(self):
        with patch("src.experiments.runner.RunWriter.append", side_effect=OSError("crash")):
            with self.assertRaises(OSError):
                self.run_measure()
        self.calls.clear()
        self.run_measure()
        self.assertEqual(len(self.calls), 8)

    def test_tampered_checkpoint_rejected_before_logs_are_rewritten(self):
        self.run_measure()
        original_log = (self.path / "queries.jsonl").read_bytes()
        checkpoint = self.path / "checkpoints/000000.json"
        value = read_json(checkpoint)
        value["payload"]["rows"][0]["query_id"] = "tampered"
        checkpoint.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            self.run_measure()
        self.assertEqual((self.path / "queries.jsonl").read_bytes(), original_log)

    def test_changed_spec_or_index_is_rejected(self):
        self.run_measure()
        order = list(self.queries)
        random.Random(42).shuffle(order)
        with self.assertRaises(ValueError):
            load_pairs(self.path / "checkpoints", asdict(self.spec), "different-index", order)
        spec = asdict(self.spec)
        spec["seed"] = 43
        with self.assertRaises(ValueError):
            load_pairs(self.path / "checkpoints", spec, "index", order)

    def test_replay_verifies_resumed_run(self):
        self.fail_at = 4
        with self.assertRaises(ConnectionError):
            self.run_measure()
        self.fail_at = None
        self.raw.clear()
        self.runner.hosting_segment = 1
        summary = self.run_measure()
        manifest = {
            "session_id": self.session.name, "variants": ["E0", "E1"],
            "query_ids": [q.query_id for q in self.queries], "run_seeds": [42],
            "config": {"variants": {"E1": {"reranker": "bge"}},
                       "retrieval": {"candidate_documents": 1, "metric_top_documents": 1},
                       "measurement": {"recall_k": [1], "mrr_k": 1}},
            "inference": {"models": {
                "embedding": {"id": "embedding", "revision": "fixed", "options": {
                    "query_instruction": "retrieve", "query_template": "Instruct: {instruction}\nQuery:{query}"}},
                "bge": {"id": "bge", "revision": "fixed"}}}}
        self.assertEqual(replay_run(self.path, manifest, self.runner.gold, "s1024-o200", 0), summary)
        rows = [json.loads(l) for l in (self.path / "queries.jsonl").read_text().splitlines()]
        self.assertEqual({r["hosting_segment"] for r in rows}, {0, 1})

    def test_session_resume_allows_new_url_but_rejects_changed_sampling(self):
        settings = load_settings("configs/experiment_v1.json")
        settings = replace(settings, storage=replace(settings.storage, work_dir=str(self.session)),
                           measurement=replace(settings.measurement, results_root=str(self.session / 'results')))
        write_json(self.session / "audit.json", {})
        pointer = self.session / "pointer.json"
        store = MagicMock()
        store.__enter__.return_value = store
        store.queries.return_value = self.queries
        store.gold.return_value = self.runner.gold
        clients = MagicMock()
        clients.__enter__.return_value = clients
        clients.snapshot.return_value = {"models": {"embedding": {"revision": "fixed"}},
                                         "endpoints": {"embedding": "https://first.example"}}
        with patch("src.experiments.runner.load_prepared", return_value={"counts": {}}), \
             patch("src.experiments.runner.SQLiteStore", return_value=store), \
             patch("src.experiments.runner.ModelClients", return_value=clients), \
             patch("src.experiments.runner.subprocess.check_output", return_value="packages"), \
             patch.object(ExperimentRunner, "measure_config", side_effect=EvaluationPaused("pause")):
            result = measure(settings, "main", "test", ["E0", "E1"], samples=3, session_file=pointer)
            session = Path(result["results"])
            before = (session / "manifest.json").read_bytes()
            original_ids = read_json(session / "manifest.json")["query_ids"]
            with self.assertRaisesRegex(ValueError, "Resume identity mismatch"):
                measure(settings, "main", "test", ["E0", "E1"], samples=4, resume=session)
            self.assertEqual((session / "manifest.json").read_bytes(), before)
            changed = replace(settings, deployment=replace(settings.deployment, model_urls={
                **settings.deployment.model_urls, "embedding": "https://second.example", "bge": "https://second.example"}))
            clients.snapshot.return_value["endpoints"] = {"embedding": "https://second.example"}
            resumed = measure(changed, "main", "test", ["E0", "E1"], samples=3, resume=session,
                              host_note="remote GPU restarted, same T4 x2 and model lock")
            manifest = read_json(session / "manifest.json")
            self.assertEqual(resumed["status"], "paused")
            self.assertEqual(len(manifest["hosting_segments"]), 2)
            self.assertEqual(manifest["query_ids"], original_ids)
            self.assertEqual(manifest["hosting_segments"][1]["endpoints"], {"embedding": "https://second.example"})
            self.assertEqual(Path(read_json(pointer)["session"]), session)

    def test_session_lock_rejects_concurrent_writer_and_releases(self):
        with session_lock(self.session):
            with self.assertRaises(ValueError):
                with session_lock(self.session):
                    pass
        with session_lock(self.session):
            pass


if __name__ == "__main__":
    unittest.main()
