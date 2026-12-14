import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.config import load_settings
from src.core.serde import read_json
from src.data.preprocessing import load_prepared, prepare
from src.data.sqlite_store import SQLiteStore
from src.workflow import configure


class WorkflowTests(unittest.TestCase):
    def test_configure_embedding_only_preserves_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "experiment.json"
            original = read_json(Path("configs/experiment_v1.json"))
            base.write_text(json.dumps(original), encoding="utf-8")
            output = base.with_name("experiment.local.json")
            configure(str(base), str(output), ["embedding=https://embedding.example"])
            actual = read_json(output)
            expected = json.loads(json.dumps(original))
            expected["deployments"]["local"]["model_urls"]["embedding"] = "https://embedding.example"
            self.assertEqual(actual, expected)
            self.assertEqual(read_json(base), original)

    def test_configure_rejects_credentials_and_different_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "experiment.json"
            base.write_text(Path("configs/experiment_v1.json").read_text(), encoding="utf-8")
            for url in ("http://host", "https://user:password@host", "https://host/v1", "https://host?token=secret"):
                with self.assertRaises(ValueError):
                    configure(str(base), str(base.with_name("local.json")), [f"embedding={url}"])
            with self.assertRaises(ValueError):
                configure(str(base), str(base.parent / "nested" / "local.json"), ["embedding=https://host"])

    def test_prepared_reuse_detects_changed_source_and_database(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            news = [{"uuid": "News-A", "Text": "Earnings increased.", "Date": "2026-01-01", "Company": [], "Symbol": []}]
            qa = [{"uuid": str(i), "question": f"Question {i}?", "type": "news", "answers": [{"source": ["News-A"]}]} for i in range(2)]
            (root / "news.json").write_text(json.dumps(news), encoding="utf-8")
            (root / "qa.json").write_text(json.dumps(qa), encoding="utf-8")
            base = load_settings("configs/experiment_v1.json")
            settings = replace(base, root=root, dataset=replace(base.dataset, news_path="news.json", qa_path="qa.json"))
            manifest = prepare(settings)
            self.assertEqual(load_prepared(settings), manifest)
            (root / "news.json").write_text(json.dumps(news) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Dataset changed"):
                load_prepared(settings)
            (root / "news.json").write_text(json.dumps(news), encoding="utf-8")
            with SQLiteStore(settings.metadata_path) as store:
                with store.connection:
                    store.connection.execute("DELETE FROM qrels")
            with self.assertRaisesRegex(ValueError, "qrels count"):
                load_prepared(settings)


if __name__ == "__main__":
    unittest.main()
