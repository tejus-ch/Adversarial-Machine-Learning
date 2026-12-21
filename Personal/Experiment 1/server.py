"""Background HTTP server for the trained medical risk classification model.

Exposes:
  GET  /health   - Health check
  POST /predict  - Normal inference endpoint returning prediction and probabilities
"""

import argparse
import json
import pickle
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).parent / "model.pkl"
with open(MODEL_PATH, "rb") as f:
    BUNDLE = pickle.load(f)

MODEL = BUNDLE["model"]
FEATURE_NAMES = BUNDLE["feature_names"]
LABELS = {0: "low_risk", 1: "high_risk"}


class ModelHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Keep background server output quiet unless needed
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html_path = Path(__file__).parent / "index.html"
            if html_path.exists():
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "features": FEATURE_NAMES})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        missing = [name for name in FEATURE_NAMES if name not in data]
        if missing:
            self._send_json(400, {"error": f"Missing features: {missing}"})
            return

        try:
            x = np.array([[float(data[name]) for name in FEATURE_NAMES]])
        except (TypeError, ValueError) as exc:
            self._send_json(400, {"error": f"Invalid feature value: {exc}"})
            return

        pred = int(MODEL.predict(x)[0])
        probs = MODEL.predict_proba(x)[0]

        self._send_json(200, {
            "prediction": pred,
            "label": LABELS[pred],
            "probabilities": {
                "low_risk": round(float(probs[0]), 6),
                "high_risk": round(float(probs[1]), 6),
            },
        })


def main():
    parser = argparse.ArgumentParser(description="Run the model inference server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ModelHandler)
    print(f"Model server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down model server.")
        server.server_close()


if __name__ == "__main__":
    main()
