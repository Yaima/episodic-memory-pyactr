"""The optional commentary, tested against a local stand-in for the OpenAI API."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")
pytest.importorskip("dotenv")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.openai_client import query_openai  # noqa: E402


@pytest.fixture
def server(monkeypatch):
    received = {"status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "  commentary\n"}}],
            }).encode()
            self.send_response(received["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{httpd.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield received
    httpd.shutdown()
    httpd.server_close()


def test_sends_the_report_and_returns_the_reply(server):
    assert query_openai("the report") == "commentary"
    assert server["path"] == "/v1/chat/completions"
    assert server["body"]["messages"][-1] == {"role": "user", "content": "the report"}


def test_errors_are_raised_and_never_returned_as_text(server):
    server["status"] = 401
    with pytest.raises(openai.AuthenticationError):
        query_openai("the report")
