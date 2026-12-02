"""Lightweight REST API server simulating AWS API Gateway + Lambda inference.

No Docker required. Exposes:
    GET  /health   -> server & model status
    GET  /history  -> recent scan audit logs
    POST /predict  -> accepts {"audio_base64": "...", "filename": "..."}

Run:
    python backend/api_server.py
"""
import base64
import json
import os
import sys
import tempfile
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.audit_store import load_history, log_scan
from src.features import load_audio
from src.predict import load_model, predict_array

HOST = "127.0.0.1"
PORT = int(os.environ.get("API_PORT", "8000"))

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL


class PredictHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "deepfake-voice-api"})
        elif self.path == "/history":
            self._send_json(200, {"items": load_history()})
        else:
            self._send_json(404, {"error": "Not found. Use POST /predict or GET /health."})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "Not found. Use POST /predict."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8") or "{}")
            audio_bytes = base64.b64decode(body["audio_base64"])
            filename = body.get("filename", "audio.wav")
            suffix = os.path.splitext(filename)[1] or ".wav"
        except Exception:
            self._send_json(400, {"error": "Send valid JSON with 'audio_base64'."})
            return

        start = time.time()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            result = predict_array(load_audio(temp_path), _get_model())
        except Exception as e:
            self._send_json(422, {"error": f"Could not process audio: {e}"})
            return
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        elapsed_ms = int((time.time() - start) * 1000)
        scan_id = str(uuid.uuid4())[:8].upper()
        result["scan_id"] = scan_id
        result["inference_ms"] = elapsed_ms

        record = log_scan(scan_id, filename, result, elapsed_ms, mode="REST API")
        print(
            f"[CloudWatch Log] POST /predict | scan_id=#{scan_id} | "
            f"file={filename} | risk={result['risk_score']}% | "
            f"latency={elapsed_ms}ms | {record['alert_status']}",
            flush=True,
        )
        self._send_json(200, result)

    def log_message(self, format, *args):
        # Suppress default noisy HTTP logs in favor of structured CloudWatch-style logs
        pass


def main():
    _get_model()
    server = HTTPServer((HOST, PORT), PredictHandler)
    print(f"Cloud API Gateway Simulator running at http://{HOST}:{PORT}/predict")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down API server.")
        server.server_close()


if __name__ == "__main__":
    main()
