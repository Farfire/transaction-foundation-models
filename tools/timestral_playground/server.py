"""Timestral playground: draw series in the browser, Timestral-5M forecasts them zero-shot (CPU, ~50 ms per call).

Run from the repo root: .venv/bin/python tools/timestral_playground/server.py  ->  http://127.0.0.1:8770
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "vendor/timestral/src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are already in the local Hugging Face cache
from timestral import TimestralForecaster  # noqa: E402

F = TimestralForecaster.from_pretrained("mistralai/Timestral-5M", revision="bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f")


def rows(x):
    """List of rows (None = missing) -> (1, R, T) float array with NaN, or None."""
    return np.array([[np.nan if v is None else float(v) for v in r] for r in x], np.float32)[None] if x else None


def forecast(req):
    h = int(req["horizon"])
    assert 1 <= h <= 1024, "horizon must be 1..1024"
    fc = F.forecast(rows(req["targets"]), h, past_covariates=rows(req.get("past")), known_covariates=rows(req.get("known")),
                    symmetric_averaging=bool(req.get("mirror", True)))
    return {"levels": list(fc.quantile_levels), "quantiles": np.nan_to_num(fc.quantiles[0].numpy()).round(3).tolist()}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        t0 = time.time()
        try:
            out = forecast(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            out["ms"] = round(1000 * (time.time() - t0))
            self.send(200, json.dumps(out).encode())
        except Exception as e:  # bad drawing (e.g. an empty target) -> message in the UI, server keeps running
            self.send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Timestral playground on http://127.0.0.1:8770", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8770), Handler).serve_forever()
