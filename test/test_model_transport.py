import json
import socket
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from src.config import load_settings
from src.models.vllm_client import ModelClients


class ModelTransportTests(unittest.TestCase):
    def setUp(self):
        self.received = []
        self.connections = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                test.connections.append(self.connection)

            def log_message(self, *args):
                pass

            def respond(self, body):
                encoded = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                self.respond({"data": [{"id": "Qwen/Qwen3-Embedding-0.6B"}]})

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                test.received.append((self.connection, self.headers["X-Request-ID"], self.headers["Connection"]))
                if self.path == "/disconnect":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return
                self.respond({"model": "wrong" if self.path == "/wrong" else "Qwen/Qwen3-Embedding-0.6B"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        settings = load_settings("configs/experiment_v1.json")
        self.settings = replace(settings, deployment=replace(settings.deployment, model_urls={"embedding": f"http://127.0.0.1:{self.server.server_port}"}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_successes_use_independent_connections_and_unique_correlation_ids(self):
        with ModelClients(self.settings, ["embedding"]) as clients:
            identity = clients.identity("embedding")
            for _ in range(2):
                clients.request("embedding", "/v1/embeddings", {})
            self.assertEqual(len(self.connections), 3)
            self.assertIsNot(self.received[0][0], self.received[1][0])
            self.assertNotEqual(self.received[0][1], self.received[1][1])
            self.assertEqual([item[2] for item in self.received], ["close", "close"])
            self.assertNotIn("transport_policy", identity)
            self.assertEqual(clients.snapshot()["transport_policy"]["retries"], 0)

    def test_disconnect_propagates_once_with_safe_correlation_context(self):
        with ModelClients(self.settings, ["embedding"]) as clients:
            with self.assertRaises(httpx.RemoteProtocolError) as caught:
                clients.request("embedding", "/disconnect", {"private": "payload-secret"})
            self.assertEqual(len(self.received), 1)
            notes = " ".join(caught.exception.__notes__)
            self.assertIn(self.received[0][1], notes)
            self.assertIn("model_key=embedding route=/disconnect", notes)
            self.assertIn("retries=0", notes)
            self.assertNotIn("payload-secret", notes)
            self.assertEqual(clients.drain(), [])

    def test_response_model_validation_is_preserved(self):
        with ModelClients(self.settings, ["embedding"]) as clients:
            with self.assertRaisesRegex(ValueError, "Unexpected model response"):
                clients.request("embedding", "/wrong", {})
            self.assertEqual(clients.drain(), [])
