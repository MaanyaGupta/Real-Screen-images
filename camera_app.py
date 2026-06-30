"""
camera_app.py
-------------
Live webcam demo for the real-photo vs screen-photo classifier.

Run:
    python camera_app.py

Then open:
    http://127.0.0.1:8000

The browser captures camera frames and sends them to this local Python server,
which runs the existing feature extractor and model_fast.json.
"""

import argparse
import base64
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from features import extract_feature_vector


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = APP_DIR / "model_fast.json"
MAX_FRAME_BYTES = 6 * 1024 * 1024


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live Screen Detector</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #1f2933;
      --muted: #697586;
      --line: #d8dee8;
      --paper: #f7f8fb;
      --panel: #ffffff;
      --accent: #0f766e;
      --accent-strong: #0b5f59;
      --warn: #b45309;
      --good: #1f8a4c;
      --bad: #b42318;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--paper);
      color: var(--ink);
    }

    main {
      width: min(1180px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 28px 0 36px;
    }

    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 20px;
    }

    h1 {
      margin: 0 0 4px;
      font-size: clamp(1.65rem, 2.4vw, 2.4rem);
      line-height: 1.08;
      letter-spacing: 0;
    }

    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 0.98rem;
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 18px;
      align-items: start;
    }

    .viewer,
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 18px 40px rgba(31, 41, 51, 0.08);
    }

    .viewer {
      overflow: hidden;
    }

    .video-wrap {
      position: relative;
      aspect-ratio: 16 / 10;
      min-height: 320px;
      background: #141820;
    }

    video,
    canvas.overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }

    video {
      transform: scaleX(-1);
    }

    canvas.capture {
      display: none;
    }

    .empty-state {
      position: absolute;
      inset: 0;
      display: grid;
      place-items: center;
      padding: 28px;
      color: #d8dee8;
      text-align: center;
      background: linear-gradient(135deg, #141820, #272f3b);
    }

    .empty-state strong {
      display: block;
      margin-bottom: 8px;
      font-size: 1.1rem;
      color: #ffffff;
    }

    .controls {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px;
      border-top: 1px solid var(--line);
    }

    .button-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    button,
    select {
      min-height: 40px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #ffffff;
      color: var(--ink);
      font: inherit;
    }

    button {
      padding: 0 14px;
      cursor: pointer;
      font-weight: 650;
    }

    button.primary {
      border-color: var(--accent);
      background: var(--accent);
      color: #ffffff;
    }

    button.primary:hover {
      background: var(--accent-strong);
    }

    button:disabled {
      cursor: not-allowed;
      opacity: 0.55;
    }

    select {
      max-width: 240px;
      padding: 0 10px;
    }

    .panel {
      padding: 18px;
    }

    .result-label {
      color: var(--muted);
      font-size: 0.83rem;
      font-weight: 750;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }

    .verdict {
      margin: 8px 0 10px;
      font-size: clamp(1.6rem, 4vw, 2.6rem);
      line-height: 1;
      letter-spacing: 0;
    }

    .score {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 10px;
      margin: 18px 0 8px;
      color: var(--muted);
    }

    .score strong {
      color: var(--ink);
      font-size: 1.35rem;
    }

    .meter {
      height: 12px;
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #eef2f6;
    }

    .meter span {
      display: block;
      width: 0%;
      height: 100%;
      background: var(--accent);
      transition: width 160ms ease, background 160ms ease;
    }

    .meta {
      display: grid;
      gap: 10px;
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.94rem;
    }

    .meta div {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
    }

    .status {
      margin-top: 18px;
      padding: 12px;
      border-radius: 7px;
      background: #f2f5f8;
      color: var(--muted);
      font-size: 0.94rem;
      line-height: 1.45;
    }

    .status.error {
      background: #fff1f0;
      color: var(--bad);
    }

    .status.ready {
      background: #ecfdf3;
      color: var(--good);
    }

    @media (max-width: 860px) {
      main {
        width: min(100vw - 22px, 680px);
        padding-top: 18px;
      }

      header,
      .controls {
        align-items: stretch;
        flex-direction: column;
      }

      .layout {
        grid-template-columns: 1fr;
      }

      .video-wrap {
        min-height: 260px;
      }

      select {
        max-width: none;
        width: 100%;
      }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Live Screen Detector</h1>
        <p class="subtitle">Camera frames are classified locally by this project&apos;s trained model.</p>
      </div>
    </header>

    <section class="layout">
      <div class="viewer">
        <div class="video-wrap">
          <video id="video" autoplay playsinline muted></video>
          <canvas id="overlay" class="overlay"></canvas>
          <canvas id="capture" class="capture"></canvas>
          <div id="emptyState" class="empty-state">
            <div>
              <strong>Camera preview is paused</strong>
              Press Start Camera and allow browser access.
            </div>
          </div>
        </div>
        <div class="controls">
          <div class="button-row">
            <button id="startBtn" class="primary">Start Camera</button>
            <button id="stopBtn" disabled>Stop</button>
          </div>
          <select id="cameraSelect" aria-label="Camera source"></select>
        </div>
      </div>

      <aside class="panel">
        <div class="result-label">Live Result</div>
        <div id="verdict" class="verdict">Waiting</div>
        <div class="score">
          <span>Screen probability</span>
          <strong id="scoreValue">--</strong>
        </div>
        <div class="meter"><span id="meterBar"></span></div>
        <div class="meta">
          <div><span>Threshold</span><strong id="thresholdValue">--</strong></div>
          <div><span>Latency</span><strong id="latencyValue">--</strong></div>
          <div><span>Model</span><strong id="modelValue">--</strong></div>
        </div>
        <div id="status" class="status">Ready to start.</div>
      </aside>
    </section>
  </main>

  <script>
    const video = document.getElementById("video");
    const capture = document.getElementById("capture");
    const overlay = document.getElementById("overlay");
    const emptyState = document.getElementById("emptyState");
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const cameraSelect = document.getElementById("cameraSelect");
    const verdict = document.getElementById("verdict");
    const scoreValue = document.getElementById("scoreValue");
    const meterBar = document.getElementById("meterBar");
    const thresholdValue = document.getElementById("thresholdValue");
    const latencyValue = document.getElementById("latencyValue");
    const modelValue = document.getElementById("modelValue");
    const statusBox = document.getElementById("status");

    let stream = null;
    let timer = null;
    let busy = false;
    let lastPrediction = null;

    function setStatus(text, kind = "") {
      statusBox.textContent = text;
      statusBox.className = kind ? `status ${kind}` : "status";
    }

    function setRunning(running) {
      startBtn.disabled = running;
      stopBtn.disabled = !running;
      emptyState.style.display = running ? "none" : "grid";
    }

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        modelValue.textContent = data.model_family || "Unavailable";
        thresholdValue.textContent = data.threshold ? data.threshold.toFixed(2) : "--";
        if (!data.ready) {
          setStatus(data.error || "Model is not ready.", "error");
        }
      } catch (err) {
        setStatus("Could not reach the local prediction server.", "error");
      }
    }

    async function listCameras() {
      cameraSelect.innerHTML = "";
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cameras = devices.filter((device) => device.kind === "videoinput");
        cameras.forEach((camera, index) => {
          const option = document.createElement("option");
          option.value = camera.deviceId;
          option.textContent = camera.label || `Camera ${index + 1}`;
          cameraSelect.append(option);
        });
        if (!cameras.length) {
          const option = document.createElement("option");
          option.textContent = "No camera found";
          cameraSelect.append(option);
        }
      } catch (err) {
        const option = document.createElement("option");
        option.textContent = "Camera list unavailable";
        cameraSelect.append(option);
      }
    }

    async function startCamera() {
      stopCamera();
      if (!navigator.mediaDevices?.getUserMedia) {
        setStatus("This browser does not support camera access.", "error");
        return;
      }

      const selectedDevice = cameraSelect.value;
      const constraints = {
        video: selectedDevice
          ? { deviceId: { exact: selectedDevice }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };

      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        video.srcObject = stream;
        await video.play();
        await listCameras();
        setRunning(true);
        setStatus("Classifying live frames.", "ready");
        timer = window.setInterval(sendFrame, 750);
        sendFrame();
        drawOverlay();
      } catch (err) {
        setRunning(false);
        setStatus(`Camera could not start: ${err.message}`, "error");
      }
    }

    function stopCamera() {
      if (timer) {
        window.clearInterval(timer);
        timer = null;
      }
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        stream = null;
      }
      video.srcObject = null;
      setRunning(false);
    }

    async function sendFrame() {
      if (!stream || busy || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        return;
      }

      busy = true;
      const maxWidth = 640;
      const ratio = video.videoHeight / Math.max(video.videoWidth, 1);
      capture.width = maxWidth;
      capture.height = Math.round(maxWidth * ratio);
      const ctx = capture.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(video, 0, 0, capture.width, capture.height);

      const frame = capture.toDataURL("image/jpeg", 0.82);
      const startedAt = performance.now();

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: frame }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || "Prediction failed.");
        }
        updatePrediction(data, performance.now() - startedAt);
      } catch (err) {
        setStatus(err.message, "error");
      } finally {
        busy = false;
      }
    }

    function updatePrediction(data, roundTripMs) {
      lastPrediction = data;
      const pct = Math.round(data.score * 100);
      const isScreen = data.label === "screen";
      verdict.textContent = isScreen ? "Screen" : "Real Photo";
      verdict.style.color = isScreen ? "var(--warn)" : "var(--good)";
      scoreValue.textContent = `${pct}%`;
      meterBar.style.width = `${pct}%`;
      meterBar.style.background = isScreen ? "var(--warn)" : "var(--good)";
      thresholdValue.textContent = data.threshold.toFixed(2);
      latencyValue.textContent = `${Math.round(data.elapsed_ms || roundTripMs)} ms`;
      modelValue.textContent = data.model_family || "Model";
      setStatus("Live result updated.", "ready");
    }

    function drawOverlay() {
      const rect = overlay.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      overlay.width = Math.max(1, Math.round(rect.width * dpr));
      overlay.height = Math.max(1, Math.round(rect.height * dpr));
      const ctx = overlay.getContext("2d");
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      ctx.scale(dpr, dpr);

      if (stream && lastPrediction) {
        ctx.lineWidth = 4;
        ctx.strokeStyle = lastPrediction.label === "screen" ? "#b45309" : "#1f8a4c";
        ctx.strokeRect(14, 14, rect.width - 28, rect.height - 28);
      }

      requestAnimationFrame(drawOverlay);
    }

    startBtn.addEventListener("click", startCamera);
    stopBtn.addEventListener("click", stopCamera);
    cameraSelect.addEventListener("change", () => {
      if (stream) startCamera();
    });
    window.addEventListener("beforeunload", stopCamera);

    loadHealth();
    listCameras();
    drawOverlay();
  </script>
</body>
</html>
"""


class Predictor:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.bundle = None
        self.error = None
        self.load()

    def load(self):
        if not self.model_path.exists():
            self.error = (
                f"Model file not found at {self.model_path}. "
                "Run `python train.py` first."
            )
            return
        try:
            with self.model_path.open("r", encoding="utf-8") as f:
                self.bundle = json.load(f)
            self.error = None
        except Exception as exc:
            self.error = f"Could not load model: {exc}"

    @property
    def ready(self):
        return self.bundle is not None and self.error is None

    @property
    def threshold(self):
        if not self.ready:
            return 0.5
        return float(self.bundle.get("suggested_threshold", 0.5))

    @property
    def model_family(self):
        if not self.ready:
            return None
        return self.bundle.get("model_type", "classifier")

    def predict(self, img_bgr):
        if not self.ready:
            raise RuntimeError(self.error or "Model is not ready.")

        x = extract_feature_vector(img_bgr)
        mean = np.array(self.bundle["scaler_mean"])
        std = np.array(self.bundle["scaler_std"])
        x_scaled = (x - mean) / std
        if "selected_idx" in self.bundle:
            x_scaled = x_scaled[self.bundle["selected_idx"]]

        model_type = self.bundle.get("model_type", "logreg")
        if model_type == "gboost":
            tree_sum = sum(_eval_tree(tree, x_scaled) for tree in self.bundle["trees"])
            raw = self.bundle["offset"] + self.bundle["learning_rate"] * tree_sum
            return float(_sigmoid(raw))
        if model_type == "random_forest":
            probs = [_eval_tree(tree, x_scaled) for tree in self.bundle["trees"]]
            return float(np.mean(probs))

        weights = np.array(self.bundle["weights"])
        bias = self.bundle["bias"]
        return float(_sigmoid(x_scaled @ weights + bias))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _eval_tree(tree, x):
    feature = tree["feature"]
    threshold = tree["threshold"]
    left = tree["children_left"]
    right = tree["children_right"]
    value = tree["value"]

    node = 0
    while left[node] != -1:
        if x[feature[node]] <= threshold[node]:
            node = left[node]
        else:
            node = right[node]
    return value[node]


def decode_data_url(data_url):
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("Expected a camera image data URL.")

    header, encoded = data_url.split(",", 1)
    if not header.startswith("data:image/"):
        raise ValueError("Only image data URLs are accepted.")

    raw = base64.b64decode(encoded, validate=True)
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError("Frame is too large.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode camera frame.")
    return img


class CameraHandler(BaseHTTPRequestHandler):
    predictor = None

    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_text(HTML, "text/html; charset=utf-8")
        elif path == "/health":
            self.send_json({
                "ready": self.predictor.ready,
                "error": self.predictor.error,
                "threshold": self.predictor.threshold,
                "model_family": self.predictor.model_family,
            })
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        if not self.predictor.ready:
            self.send_json({"error": self.predictor.error}, HTTPStatus.SERVICE_UNAVAILABLE)
            return

        try:
            length = int(self.headers.get("content-length", "0"))
            if length <= 0 or length > MAX_FRAME_BYTES * 2:
                raise ValueError("Request body is empty or too large.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            img = decode_data_url(payload.get("image"))

            start = cv2.getTickCount()
            score = self.predictor.predict(img)
            elapsed_ms = (cv2.getTickCount() - start) * 1000 / cv2.getTickFrequency()
            threshold = self.predictor.threshold

            self.send_json({
                "score": score,
                "label": "screen" if score >= threshold else "real",
                "threshold": threshold,
                "elapsed_ms": elapsed_ms,
                "model_family": self.predictor.model_family,
            })
        except Exception as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def send_text(self, text, content_type, status=HTTPStatus.OK):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="Run the live camera classifier web page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    CameraHandler.predictor = Predictor(args.model)
    server = ThreadingHTTPServer((args.host, args.port), CameraHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Serving live camera demo at {url}")
    if not CameraHandler.predictor.ready:
        print(CameraHandler.predictor.error)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
