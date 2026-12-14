from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.config import load_settings
from src.core.serde import read_json, write_json
from src.server.settings import load_settings as serving_settings, load_model_lock
from src.study import SESSIONS, verify_study
from src.workflow import main


ROOT = Path(__file__).resolve().parents[1]


class StudyReleaseTests(unittest.TestCase):
    def test_only_reported_models_are_exposed(self):
        settings = load_settings(ROOT / 'configs/experiment_v1.json')
        self.assertEqual(set(settings.variants), {'E0', 'E1', 'E2'})
        serving = serving_settings(ROOT / 'configs/serving.json')
        lock = load_model_lock(serving)
        self.assertEqual(set(lock['models']), {'embedding', 'bge', 'qwen'})
        self.assertEqual(set(settings.deployment.model_urls), {'embedding', 'bge', 'qwen'})

    def test_live_workflow_defaults_to_reported_sample(self):
        with patch('sys.argv', ['workflow', 'measure', '--config', 'configs/experiment_v1.json']), \
             patch('src.workflow.preflight'), patch('src.workflow.check'), \
             patch('src.workflow.measure', return_value={}) as measure:
            main()
        self.assertEqual(measure.call_args.kwargs['samples'], 200)

    def test_combined_replay_rejects_different_question_subsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, session in enumerate(SESSIONS.values()):
                ids = [str(i) for i in range(200)]
                if index:
                    ids[-1] = 'different'
                write_json(root / 'results/financial-news-reranking-v1' / session / 'manifest.json', {
                    'runs': 5, 'query_ids': ids, 'hosting_segments': []})
            with patch('src.study.replay', return_value={'summary': {}}):
                with self.assertRaisesRegex(ValueError, 'different query subsets'):
                    verify_study(root)


if __name__ == '__main__':
    unittest.main()
