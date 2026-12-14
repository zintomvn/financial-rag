import io
import json
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
import unittest

import server
from src.workflow import configure
from src.core.serde import read_json
from pathlib import Path
import tempfile


class ServerCLITests(unittest.TestCase):
    def run_cli(self, arguments):
        output = io.StringIO()
        with patch('sys.argv', ['server.py', *arguments]), redirect_stdout(output):
            server.main()
        return json.loads(output.getvalue())

    def test_dry_run_uses_frozen_model_and_gpu_overrides(self):
        payload = self.run_cli(['--model', 'qwen', '--gpu', '2', '--port', '9002', '--memory', '0.5', '--dry-run'])
        command = payload['command']
        self.assertEqual(payload['CUDA_VISIBLE_DEVICES'], '2')
        self.assertEqual(command[command.index('--port')+1], '9002')
        self.assertEqual(command[command.index('--gpu-memory-utilization')+1], '0.5')
        self.assertEqual(command[command.index('--revision')+1], read_json(Path('configs/models.lock.json'))['models']['qwen']['revision'])

    def test_rejects_invalid_resource_settings(self):
        for options in (['--memory', '1.2'], ['--port', '0'], ['--gpu', '-1'], ['--tensor-parallel-size', '2']):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), patch('sys.argv', ['server.py', '--model', 'bge', *options]):
                with self.assertRaises(SystemExit):
                    server.main()

    def test_loopback_http_configures_native_service_ports(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)/'experiment.json'
            base.write_text(Path('configs/experiment_v1.json').read_text(), encoding='utf-8')
            configure(str(base), str(base.with_name('local.json')), ['embedding=http://127.0.0.1:8000', 'bge=http://localhost:8001'])
            urls = read_json(base.with_name('local.json'))['deployments']['local']['model_urls']
            self.assertEqual(urls['bge'], 'http://localhost:8001')
            with self.assertRaises(ValueError):
                configure(str(base), str(base.with_name('local.json')), ['embedding=http://remote.example:8000'])


if __name__ == '__main__':
    unittest.main()
