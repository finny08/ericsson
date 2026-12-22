"""Zero-dependency HTTP server for Ericsson.

    python server.py            # http://localhost:8000

POST /analyze  {"text": "..."}  ->  {"p_ai": 0.73, "verdict": "...", "signals": [...]}
GET  /         serves web/index.html
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from model import MODEL_PATH, LogisticModel

MIN_WORDS = 60
WEB = Path(__file__).parent / "web"
_model: LogisticModel | None = None


def get_model() -> LogisticModel:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("no trained model — run: python evaluate.py")
        _model = LogisticModel.load()
    return _model


def analyze(text: str) -> dict:
    n_words = len(text.split())
    if n_words < MIN_WORDS:
        raise ValueError(
            f"text too short ({n_words} words; need {MIN_WORDS}+). "
            "Short text carries too little signal for any meaningful verdict."
        )
    model = get_model()
    p = model.predict_proba(text)
    if p >= 0.75:
        verdict = "likely AI-generated"
    elif p >= 0.55:
        verdict = "leaning AI — low confidence"
    elif p > 0.45:
        verdict = "unclear — do not rely on this"
    elif p > 0.25:
        verdict = "leaning human — low confidence"
    else:
        verdict = "likely human-written"
    return {"p_ai": round(p, 3), "verdict": verdict,
            "n_words": n_words, "signals": model.explain(text, top=99)}  # all; UI decides how many


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict | bytes, ctype: str = "application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/analyze":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            text = data.get("text", "")
            if not isinstance(text, str) or not text.strip():
                self._send(400, {"error": "body must be JSON with a non-empty 'text' field"})
                return
            self._send(200, analyze(text))
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except FileNotFoundError as e:
            self._send(503, {"error": str(e)})
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON body"})
        except Exception:  # noqa: BLE001 — last-resort guard so the server never dies mid-request
            self._send(500, {"error": "internal error"})

    def log_message(self, fmt, *args):  # quieter logs
        print(f"{self.address_string()} {fmt % args}")


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))  # hosts like Render inject PORT
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"Ericsson on http://localhost:{port}")
    HTTPServer((host, port), Handler).serve_forever()
