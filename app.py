"""Local inspection dashboard and JSON service."""
import argparse
import base64
from collections import deque
from io import BytesIO
import json
import os
from threading import Lock

from flask import Flask, request, send_file, jsonify, Response
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import numpy as np
from PIL import Image, UnidentifiedImageError

from investigation import investigation
from inspection import Inspector, ResNetPatches, benchmark, dataset, sample, texture


def build():
    mode = os.getenv("FEATURES", "texture")
    if mode not in ("texture", "resnet"):
        raise ValueError("FEATURES must be texture or resnet")
    if mode == "resnet":
        import torch
        torch.set_num_threads(2)
    count = os.getenv("CALIBRATION_COUNT")
    fit, calibration, test = dataset(os.getenv("MVTEC"), int(count) if count else None)
    model = Inspector(fit, calibration, ResNetPatches() if mode == "resnet" else texture,
                      method=os.getenv("CALIBRATION", "percentile"))
    return model, test


def create_app():
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
    model, _ = build()
    registry = CollectorRegistry()
    decisions = Counter("inspection_decisions", "Completed inspections", ["result"], registry=registry)
    latency = Histogram("inspection_seconds", "Model time excluding HTTP and decoding",
                        buckets=(.0005, .001, .002, .005, .010, .025, .05, .1, .25, 1),
                        registry=registry)
    history = deque(maxlen=100)
    lock = Lock()

    @app.get("/")
    def home():
        return send_file("index.html")

    @app.get("/localPanel.js")
    def panel_script():
        return send_file("localPanel.js", mimetype="text/javascript")

    @app.get("/ready")
    def ready():
        return jsonify(ready=True)

    @app.get("/prometheus")
    def prometheus():
        return Response(generate_latest(registry), content_type=CONTENT_TYPE_LATEST)

    @app.get("/metrics")
    def metrics():
        with lock:
            rows = list(history)
        return jsonify(count=len(rows), alerts=sum(x[0] for x in rows),
                       p95_ms=float(np.percentile([x[1] for x in rows], 95)) if rows else None)

    @app.post("/inspect")
    def inspect_image():
        example = request.args.get("example")
        if example in ("good", "scratch", "faint"):
            image = sample(223 if example == "faint" else 225, example != "good")
        else:
            try:
                with Image.open(BytesIO(request.get_data()), formats=["PNG", "JPEG"]) as source:
                    if source.width * source.height > 12_000_000:
                        return jsonify(error="Maximum 12 megapixels"), 413
                    image = source.convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                return jsonify(error="Send PNG or JPEG bytes"), 400
        result = model.score(image)
        if "line" in request.args:
            try:
                result["investigation"] = investigation(result, model.threshold, request.args["line"])
            except ValueError:
                return jsonify(error="Select L1, L2, L3 or L4"), 400
        alert = result["score"] > model.threshold
        with lock:
            history.append((alert, result["ms"]))
        decisions.labels("review" if alert else "accept").inc()
        latency.observe(result["ms"] / 1000)
        buf = BytesIO()
        image.resize((256, 256)).save(buf, "PNG")
        return jsonify(**result, alert=alert, threshold=model.threshold,
                       calibration=model.method, normal_count=len(model.calibration),
                       features=os.getenv("FEATURES", "texture"),
                       source="MVTec" if os.getenv("MVTEC") else "Synthetic",
                       preview=base64.b64encode(buf.getvalue()).decode())


    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    if parser.parse_args().benchmark:
        print(json.dumps(benchmark(*build()), indent=2))
    else:
        create_app().run(port=8080)
