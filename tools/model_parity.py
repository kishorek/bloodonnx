#!/usr/bin/env python3
"""Compare bloodonnx against ONNX Runtime on deterministic inputs for the OCR models.

Usage: model_parity.py MODELS_DIR [BLOODONNX_BIN]
Requires onnxruntime + numpy.
"""
import re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import onnxruntime as ort

MODELS = Path(sys.argv[1])
BIN = sys.argv[2] if len(sys.argv) > 2 else './bloodonnx'
TMP = Path(tempfile.mkdtemp(prefix='bloodonnx_parity_'))
CASES = [
    ('det', 'det.onnx', (1, 3, 608, 960), 1),
    ('rec_en', 'en.onnx', (1, 3, 48, 320), 1),
    ('rec_ta', 'ta.onnx', (1, 3, 48, 320), 1),
]

def main():
    print(f'{"model":8} {"shape":18} {"max_abs":>10} {"mean_abs":>10} {"ORT ms":>8} {"bloodonnx ms":>12} {"ratio":>7}')
    for name, file, shape, seed in CASES:
        x = (np.random.default_rng(seed).random(shape, dtype=np.float32) * 2 - 1).astype(np.float32)
        inp = TMP / f'{name}.f32'; out = TMP / f'{name}_out.f32'
        x.tofile(inp)
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(MODELS / file), so)
        sess.run(None, {sess.get_inputs()[0].name: x})
        ts = []
        for _ in range(5):
            t = time.perf_counter(); y = sess.run(None, {sess.get_inputs()[0].name: x})[0]; ts.append(time.perf_counter() - t)
        ort_ms = sorted(ts)[2] * 1000.0
        shape_s = ','.join(str(d) for d in shape)
        r = subprocess.run([BIN, 'run', str(MODELS / file), shape_s, str(inp), str(out), '--repeat', '5'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(name, 'FAILED', r.stderr.strip()); continue
        m = re.search(r'run_avg=([0-9.]+)ms', r.stdout)
        bo_ms = float(m.group(1)) if m else 0.0
        b = np.fromfile(out, dtype=np.float32).reshape(y.shape)
        d = np.abs(y - b)
        print(f'{name:8} {str(shape):18} {float(d.max()):10.2e} {float(d.mean()):10.2e} {ort_ms:8.1f} {bo_ms:12.1f} {bo_ms/ort_ms:6.2f}x')

if __name__ == '__main__':
    main()
