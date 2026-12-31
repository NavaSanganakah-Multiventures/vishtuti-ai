import importlib.util
import json
import os
import unittest
from pathlib import Path

os.environ["LOAD_MODEL_ON_STARTUP"] = "0"

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

P = Path(__file__).resolve().parents[1] / "serving" / "app.py"
SPEC = importlib.util.spec_from_file_location("serving_app", P)
srv = importlib.util.module_from_spec(SPEC)
if HAS_DEPS:
    SPEC.loader.exec_module(srv)

FAKE_TEXT = "नमस्ते! मैं विदुर हूँ।"
CAPTURED = {}


def fake_generate(messages, max_tokens, temperature, repetition_penalty):
    CAPTURED["messages"] = messages
    CAPTURED["max_tokens"] = max_tokens
    CAPTURED["repetition_penalty"] = repetition_penalty
    return FAKE_TEXT, 10, 5


def fake_stream(messages, max_tokens, temperature, repetition_penalty):
    CAPTURED["messages"] = messages
    yield "नमस्ते! "
    yield "मैं विदुर हूँ।"


@unittest.skipUnless(HAS_DEPS, "fastapi/httpx not installed (run serving-smoke workflow)")
class ServingAppTests(unittest.TestCase):
    def setUp(self):
        self._orig_model = srv._MODEL
        self._orig_gen = srv._generate_text
        self._orig_stream = srv._generate_stream
        srv._MODEL = object()
        srv._generate_text = fake_generate
        srv._generate_stream = fake_stream
        CAPTURED.clear()
        from fastapi.testclient import TestClient

        self.client = TestClient(srv.app)

    def tearDown(self):
        srv._MODEL = self._orig_model
        srv._generate_text = self._orig_gen
        srv._generate_stream = self._orig_stream

    def test_health_and_root(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertTrue(root.json()["persona"])

    def test_models_endpoint(self):
        resp = self.client.get("/v1/models")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["data"][0]["id"], srv.MODEL_ID)

    def test_persona_injected_and_reply_shape(self):
        resp = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "नमस्ते"}]},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["choices"][0]["message"]["content"], FAKE_TEXT)
        self.assertEqual(body["model"], srv.MODEL_ID)
        self.assertEqual(body["usage"]["total_tokens"], 15)
        sent = CAPTURED["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertIn("विदुर", sent[0]["content"])
        self.assertIn("/no_think", sent[-1]["content"])
        self.assertEqual(CAPTURED["repetition_penalty"], 1.12)

    def test_client_system_merged_after_persona(self):
        resp = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "छोटा जवाब दो"},
                    {"role": "user", "content": "धर्म क्या है?"},
                ]
            },
        )
        self.assertEqual(resp.status_code, 200)
        system = CAPTURED["messages"][0]["content"]
        self.assertIn("विदुर", system)
        self.assertIn("छोटा जवाब दो", system)

    def test_validation_errors(self):
        empty = self.client.post("/v1/chat/completions", json={"messages": []})
        self.assertEqual(empty.status_code, 400)
        no_user = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "system", "content": "केवल सिस्टम"}]},
        )
        self.assertEqual(no_user.status_code, 400)

    def test_streaming_sse(self):
        resp = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "नमस्ते"}],
                "stream": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.text
        self.assertIn("[DONE]", body)
        parts = []
        for line in body.splitlines():
            if line.startswith("data: ") and "[DONE]" not in line:
                chunk = json.loads(line[len("data: "):])
                parts.append(chunk["choices"][0]["delta"].get("content", ""))
        self.assertEqual("".join(parts), FAKE_TEXT)


if __name__ == "__main__":
    unittest.main()
