#!/usr/bin/env python3
"""Benchmark bloodonnx on a real synthetic page (det + grouped rec) against ONNX Runtime.

Usage: page_bench.py PAGE.png MODELS_DIR BLOODONNX_BIN
Requires: numpy, opencv-python-headless, onnxruntime.
"""
import math, re, subprocess, sys, tempfile, time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

PAGE = Path(sys.argv[1]); MODELS = Path(sys.argv[2]); BIN = sys.argv[3]
TMP = Path(tempfile.mkdtemp(prefix='bloodonnx_bench_'))

DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)

def det_preprocess(img):
    h, w = img.shape[:2]
    scale = 960.0 / max(h, w)
    nh = max(32, int(round(h * scale / 32)) * 32)
    nw = max(32, int(round(w * scale / 32)) * 32)
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = ((r.astype(np.float32) / 255.0 - DET_MEAN) / DET_STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32), (nw, nh)

def det_boxes(prob, src_w, src_h):
    mask = (prob > 0.3).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    h, w = prob.shape
    for i in range(1, n):
        x0, y0, bw, bh, _ = stats[i]
        if bw < 3 or bh < 3: continue
        ys, xs = np.where(lab == i)
        score = float(prob[ys, xs].mean())
        if score < 0.6: continue
        grow = bw * bh * 1.5 / (2.0 * (bw + bh))
        sx, sy = src_w / w, src_h / h
        q = [max(0.0, (x0 - grow) * sx), max(0.0, (y0 - grow) * sy),
             min(float(src_w), (x0 + bw + grow) * sx), min(float(src_h), (y0 + bh + grow) * sy)]
        if q[2] - q[0] >= 3 and q[3] - q[1] >= 3: boxes.append(q)
    return boxes

def rec_prep(img, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0 = max(0, min(img.shape[1] - 1, x0)); x1 = max(x0 + 1, min(img.shape[1], x1))
    y0 = max(0, min(img.shape[0] - 1, y0)); y1 = max(y0 + 1, min(img.shape[0], y1))
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    target_w = max(1, min(3200, int(math.ceil(48.0 * cw / max(1, ch)))))
    bucket = min(3200, max(32, int(math.ceil(target_w / 32.0)) * 32))
    res = cv2.resize(crop, (target_w, 48), interpolation=cv2.INTER_LINEAR)
    res = (res.astype(np.float32) / 255.0 - 0.5) / 0.5
    pad = np.zeros((48, bucket, 3), np.float32); pad[:, :target_w] = res
    return np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32), bucket

def decode(out, chars):
    idx = out.argmax(-1); prev = -1; txt = ''; confs = []
    for t, k in enumerate(idx):
        if k != prev and k != 0:
            txt += (' ' if k == len(chars) + 1 else chars[k - 1])
            confs.append(float(out[t, k]))
        prev = k
    return txt, (sum(confs) / len(confs) if confs else 0.0)

def looks_latin(s): return sum(c.isascii() and c.isalpha() for c in s) > sum('\u0b80' <= c <= '\u0bff' for c in s)

def run_blood(model, x, repeat=3):
    f = TMP / 'in.f32'; o = TMP / 'out.f32'
    x.astype(np.float32).tofile(f)
    shape = ','.join(str(d) for d in x.shape)
    r = subprocess.run([BIN, 'run', str(model), shape, str(f), str(o), '--repeat', str(repeat)], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr)
    m = re.search(r'run_avg=([0-9.]+)ms', r.stdout)
    return np.fromfile(o, dtype=np.float32), float(m.group(1)) if m else 0.0

def main():
    img = cv2.imread(str(PAGE))
    H, W = img.shape[:2]
    det_x, (nw, nh) = det_preprocess(img)
    # ONNX Runtime reference
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    ref_times = {}
    t0 = time.perf_counter()
    s_det = ort.InferenceSession(str(MODELS / 'det.onnx'), so)
    prob_ref = s_det.run(None, {'x': det_x})[0][0, 0]
    ref_times['det'] = (time.perf_counter() - t0) * 1000
    boxes = det_boxes(prob_ref, W, H)
    s_ta = ort.InferenceSession(str(MODELS / 'ta.onnx'), so)
    s_en = ort.InferenceSession(str(MODELS / 'en.onnx'), so)
    ta_chars = [c for c in (MODELS / 'ta.chars.txt').read_text(encoding='utf-8').split('\n') if c]
    en_chars = [c for c in (MODELS / 'en.chars.txt').read_text(encoding='utf-8').split('\n') if c]
    groups = {}
    for b in boxes:
        x, bucket = rec_prep(img, b)
        groups.setdefault(bucket, []).append(x)
    ref_rec_ms = 0.0; ref_lines = []
    ta_out = {}
    for bucket, xs in groups.items():
        batch = np.concatenate(xs, axis=0)
        t = time.perf_counter(); ys = s_ta.run(None, {'x': batch})[0]; ref_rec_ms += (time.perf_counter() - t) * 1000
        for i in range(len(xs)):
            txt, conf = decode(ys[i], ta_chars)
            ta_out[(bucket, i)] = (txt, conf, batch[i:i+1])
            ref_lines.append((txt, conf, bucket, i))
    need = [(k, v) for k, v in ta_out.items() if v[1] < 0.75 or (looks_latin(v[0]) and v[1] < 0.95)]
    if need:
        en_groups = {}
        for k, v in need: en_groups.setdefault(k[0], []).append((k, v[2]))
        for bucket, items in en_groups.items():
            batch = np.concatenate([it[1] for it in items], axis=0)
            t = time.perf_counter(); ys = s_en.run(None, {'x': batch})[0]; ref_rec_ms += (time.perf_counter() - t) * 1000
            for j, (k, _) in enumerate(items):
                txt, conf = decode(ys[j], en_chars)
                ref_lines.append(('EN:' + txt, conf, k[0], k[1]))
    ref_total = ref_times['det'] + ref_rec_ms
    # Blood runtime
    prob_bo, det_ms = run_blood(MODELS / 'det.onnx', det_x, repeat=3)
    prob_bo = prob_bo.reshape(prob_ref.shape)
    boxes_bo = det_boxes(prob_bo, W, H)
    maxdiff = float(np.max(np.abs(prob_bo - prob_ref)))
    bo_rec_ms = 0.0; bo_lines = []
    # group identical to reference boxes for a fair model-time comparison
    bo_groups = {}
    for b in boxes_bo:
        x, bucket = rec_prep(img, b)
        bo_groups.setdefault(bucket, []).append(x)
    bo_ta_out = {}
    for bucket, xs in bo_groups.items():
        batch = np.concatenate(xs, axis=0)
        ys, ms = run_blood(MODELS / 'ta.onnx', batch, repeat=2); bo_rec_ms += ms
        ys = ys.reshape(len(xs), -1, len(ta_chars) + 2)
        for i in range(len(xs)):
            txt, conf = decode(ys[i], ta_chars)
            bo_ta_out[(bucket, i)] = (txt, conf, batch[i:i+1])
            bo_lines.append((txt, conf, bucket, i))
    need2 = [(k, v) for k, v in bo_ta_out.items() if v[1] < 0.75 or (looks_latin(v[0]) and v[1] < 0.95)]
    if need2:
        en_groups = {}
        for k, v in need2: en_groups.setdefault(k[0], []).append((k, v[2]))
        for bucket, items in en_groups.items():
            batch = np.concatenate([it[1] for it in items], axis=0)
            ys, ms = run_blood(MODELS / 'en.onnx', batch, repeat=2); bo_rec_ms += ms
            ys = ys.reshape(len(items), -1, len(en_chars) + 2)
            for j, (k, _) in enumerate(items):
                txt, conf = decode(ys[j], en_chars)
                bo_lines.append(('EN:' + txt, conf, k[0], k[1]))
    bo_total = det_ms + bo_rec_ms
    print(f'page {W}x{H} det input {nw}x{nh} lines {len(boxes_bo)}')
    print(f'det boxes match: {boxes == boxes_bo}; max prob diff {maxdiff:.2e}')
    print(f'ORT        det={ref_times["det"]:.0f}ms rec={ref_rec_ms:.0f}ms total={ref_total:.0f}ms')
    print(f'bloodonnx  det={det_ms:.0f}ms rec={bo_rec_ms:.0f}ms total={bo_total:.0f}ms  ({bo_total/ref_total:.2f}x ORT)')
    print('bloodonnx text:')
    for l in bo_lines: print(f'  [{l[0][:3] if l[0].startswith("EN:") else "ta"}] {l[0].replace("EN:","")} ({l[1]:.3f})')

if __name__ == '__main__':
    main()
