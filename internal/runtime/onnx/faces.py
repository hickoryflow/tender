# Tender's face server (contract 1.27.0): InsightFace buffalo_l's SCRFD
# detector and ArcFace embedder on ONNX Runtime, on 127.0.0.1 only.
# Tender writes this file from its own binary; the model's files are only
# read as ONNX graphs, so no code from the model runs.
#
#   python -I faces.py --model-dir DIR --port N [--threads N]
#
# GET /health answers 200 once both models are loaded and have run once.
# POST /v1/faces takes multipart/form-data with image, min_score and
# max_faces, and answers JSON as the contract says. Nothing from a request
# is logged or written.

import argparse
import email.parser
import email.policy
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from PIL import Image

Image.MAX_IMAGE_PIXELS = 80_000_000  # Roundhouse sends at most 4096 px a side
MAX_BODY = 25 << 20

DET_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS = 2
NMS_IOU = 0.4

# ArcFace's 112x112 landmark template (insightface.utils.face_align).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


class BadRequest(Exception):
    pass


class Faces:
    def __init__(self, model_dir, threads):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if threads:
            opts.intra_op_num_threads = threads
        cpu = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(os.path.join(model_dir, "det_10g.onnx"), opts, providers=cpu)
        self.rec = ort.InferenceSession(os.path.join(model_dir, "w600k_r50.onnx"), opts, providers=cpu)
        self.det_in = self.det.get_inputs()[0].name
        self.rec_in = self.rec.get_inputs()[0].name
        self.centers = {}
        self.lock = threading.Lock()

    def anchor_centers(self, stride):
        c = self.centers.get(stride)
        if c is None:
            n = DET_SIZE // stride
            ys, xs = np.mgrid[:n, :n]
            c = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            c = np.repeat(c, ANCHORS, axis=0)
            self.centers[stride] = c
        return c

    def detect(self, img, min_score):
        """SCRFD on an RGB uint8 array: boxes (N,4) as x1,y1,x2,y2, scores, landmarks (N,5,2)."""
        h, w = img.shape[:2]
        if h > w:
            nh, nw = DET_SIZE, max(1, int(DET_SIZE * w / h))
        else:
            nw, nh = DET_SIZE, max(1, int(DET_SIZE * h / w))
        scale = nh / h
        resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
        canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.float32)
        canvas[:nh, :nw] = resized
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.det.run(None, {self.det_in: blob})
        boxes, scores, kpss = [], [], []
        for i, stride in enumerate(STRIDES):
            s = outs[i].reshape(-1)
            d = outs[i + 3].reshape(-1, 4) * stride
            k = outs[i + 6].reshape(-1, 10) * stride
            c = self.anchor_centers(stride)
            keep = np.where(s >= min_score)[0]
            if keep.size == 0:
                continue
            c, d, k = c[keep], d[keep], k[keep]
            boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=1))
            kpss.append(np.tile(c, 5).reshape(-1, 5, 2) + k.reshape(-1, 5, 2))
            scores.append(s[keep])
        if not scores:
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))
        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        keep = nms(boxes, scores, NMS_IOU)
        return boxes[keep], scores[keep], kpss[keep]

    def embed(self, img, kps):
        """ArcFace on the face aligned to the 112x112 template: a unit vector."""
        m = similarity(kps.astype(np.float64), ARCFACE_DST)
        # Pillow maps output pixel centres (x+0.5) to input coordinates, so
        # the inverse transform is shifted by half a pixel on both sides to
        # match OpenCV's warpAffine, which InsightFace uses.
        inv = np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]
        a = inv[:, :2]
        t = inv[:, 2] - a @ np.array([0.5, 0.5]) + 0.5
        coeffs = (a[0, 0], a[0, 1], t[0], a[1, 0], a[1, 1], t[1])
        face = Image.fromarray(img).transform((112, 112), Image.AFFINE, coeffs, resample=Image.BILINEAR)
        x = (np.asarray(face, dtype=np.float32) - 127.5) / 127.5
        v = self.rec.run(None, {self.rec_in: x.transpose(2, 0, 1)[None]})[0].reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def run(self, data, min_score, max_faces):
        try:
            im = Image.open(io.BytesIO(data))
            if im.format not in ("JPEG", "PNG"):
                raise BadRequest("image must be a JPEG or PNG")
            img = np.asarray(im.convert("RGB"))
        except BadRequest:
            raise
        except Exception:
            raise BadRequest("could not decode the image")
        h, w = img.shape[:2]
        with self.lock:
            boxes, scores, kpss = self.detect(img, min_score)
            order = np.argsort(-scores)[:max_faces]
            faces = []
            for i in order:
                x1, y1, x2, y2 = boxes[i]
                x1, x2 = min(max(x1, 0), w), min(max(x2, 0), w)
                y1, y2 = min(max(y1, 0), h), min(max(y2, 0), h)
                faces.append({
                    "box": [round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                    "score": round(float(scores[i]), 4),
                    "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in kpss[i]],
                    "embedding": [float(v) for v in self.embed(img, kpss[i]).astype(np.float32)],
                })
        return {"image": {"width": w, "height": h}, "faces": faces}


def nms(boxes, scores, iou):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= iou)[0] + 1]
    return np.array(keep, dtype=np.int64)


def similarity(src, dst):
    """Umeyama's least-squares similarity transform from src to dst, as a 2x3
    matrix, as skimage's SimilarityTransform.estimate computes it."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    u, sig, vt = np.linalg.svd(cov)
    e = np.eye(2)
    if np.linalg.det(cov) < 0:
        e[1, 1] = -1
    r = u @ e @ vt
    scale = np.trace(np.diag(sig) @ e) / s.var(0).sum()
    t = mu_d - scale * r @ mu_s
    return np.hstack([scale * r, t[:, None]])


def parse_form(content_type, body):
    if not content_type.lower().startswith("multipart/form-data"):
        raise BadRequest("body must be multipart/form-data")
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise BadRequest("body must be multipart/form-data")
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name and name not in fields:
            fields[name] = part.get_payload(decode=True) or b""
    return fields


def number(fields, name, default, kind, lo, hi):
    raw = fields.get(name)
    if raw is None or raw.strip() == b"":
        return default
    try:
        v = kind(raw.decode("ascii").strip())
    except (ValueError, UnicodeDecodeError):
        raise BadRequest(f"{name} must be a number")
    if not lo <= v <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return v


def handler(faces):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, code, obj):
            b = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def error(self, code, msg):
            self.reply(code, {"message": msg})

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok"})
            else:
                self.error(404, "not found")

        def do_POST(self):
            if self.path != "/v1/faces":
                self.error(404, "not found")
                return
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.error(411, "Content-Length required")
                return
            if n > MAX_BODY:
                self.close_connection = True
                self.error(413, "request body too large")
                return
            body = self.rfile.read(n)
            try:
                fields = parse_form(self.headers.get("Content-Type", ""), body)
                if not fields.get("image"):
                    raise BadRequest("the image field is required")
                min_score = number(fields, "min_score", 0.5, float, 0.0, 1.0)
                max_faces = number(fields, "max_faces", 50, int, 1, 1000)
                out = faces.run(fields["image"], min_score, max_faces)
            except BadRequest as e:
                self.error(400, str(e))
                return
            except Exception as e:
                # The exception's type only: its text could hold image data.
                self.error(500, "face detection failed: " + type(e).__name__)
                return
            self.reply(200, out)

    return H


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    faces = Faces(a.model_dir, a.threads)
    # Run both models once so a broken file fails here, not on a request.
    faces.detect(np.zeros((64, 64, 3), dtype=np.uint8), 0.5)
    faces.embed(np.zeros((112, 112, 3), dtype=np.uint8), ARCFACE_DST.copy())
    print("faces: models loaded", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(faces))
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
