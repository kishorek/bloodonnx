# bloodonnx

A clean-room, OCR-focused ONNX runtime written in pure [Blood](https://github.com/anomalyco/blood).
It runs PaddleOCR's PP-OCRv5 mobile detection and recognition models in `float32`
without ONNX Runtime, Python, or a C inference library at runtime.

Built after profiling `onnxrt-blood` on Hemoglyph's models: the old path was
~16–18× slower than ONNX Runtime because elementwise ops were scalar `f64` loops and
convolutions used generic `f64` kernels. `bloodonnx` is a fresh implementation with
`f32` tensors, SIMD elementwise kernels, register-blocked convolutions and fused
Conv epilogues. It shares no code with `onnxrt-blood`.

## Benchmark

Host: Linux arm64 (2× Neoverse-N1 cores), Blood 0.0.26, Clang 18, single-thread
inference. Same models (`PP-OCRv5_mobile_det`, `en_PP-OCRv5_mobile_rec`,
`ta_PP-OCRv5_mobile_rec`), ONNX Runtime 1.32.0 (CPU, 1 thread) as reference.

| Workload | ONNX Runtime | bloodonnx | Ratio |
| --- | ---: | ---: | ---: |
| Detection `[1,3,608,960]` | 345 ms | 645 ms | 1.87× |
| English rec `[1,3,48,320]` | 55 ms | 130 ms | 2.37× |
| Tamil rec `[1,3,48,320]` | 55 ms | 130 ms | 2.39× |
| Full Hemoglyph test page (det + grouped rec) | 1.10 s | 2.20 s | 2.00× |

Compared with the previous pure-Blood `onnxrt-blood` path on the same test page
(26.0 s), `bloodonnx` is **~12× faster**: detection drops from 6.99 s to 0.67 s and
recognition from 19.0 s to 1.53 s. The page benchmark uses the Hemoglyph pipeline's
updated fallback rule (skip the English rerun for Latin-looking lines when the Tamil
model is already >= 0.95 confident); with the old always-rerun rule the page is 3.14 s
(1.50 s ONNX Runtime). The six detected boxes and the recognised text match; detection
probability maps differ by at most `5.1e-4` (sigmoid/exp rounding) with mean error
`3e-7`.

### Numerical parity (random inputs, same tensors)

| Model | max abs | mean abs |
| --- | ---: | ---: |
| detection | `1.38e-07` | `2.01e-08` |
| English rec | `2.74e-06` | `6.91e-09` |
| Tamil rec | `4.95e-06` | `5.45e-09` |

The fused Conv epilogue changes rounding slightly (bias is accumulated inside the
convolution and scalar affine ops are composed); outputs stay within this tolerance.

## What is implemented

- Clean-room ONNX protobuf reader (nodes, initializers, attributes, value info, opset)
  with bounds checks; no dependency beyond Blood `std`.
- `float32` tensors and `int64` shape/index tensors; dynamic batch/spatial sizes.
- Graph optimiser:
  - Identity elimination by alias rewriting.
  - `BatchNormalization` folded into the producing `Conv` weights and bias.
  - Constant channel-bias `Add` folded into `Conv` / `ConvTranspose` bias.
  - Scalar `Mul`/`Add`/`HardSwish` chains folded into a Conv epilogue
    (`pre_scale`, `pre_shift`, HardSwish, `post_scale`, `post_shift`), applied in one
    pass over the output.
- Kernels:
  - `Conv`: cache-blocked 1×1 GEMM (4 output channels × 16 columns, K/N tiling so the
    input panel stays in L2), depthwise SIMD (stride 1/2), 3×3 stride-1 im2col + GEMM
    per row, generic output-stationary fallback for other shapes/groups.
  - `ConvTranspose`: fast 2×2 stride-2 upsampling plus generic fallback.
  - `BatchNormalization`, `Add`/`Sub`/`Mul`/`Div` (same shape, scalar, per-channel
    `[1,C,1,1]`, last-axis vector, general broadcast), `HardSwish`, `HardSigmoid`,
    `Relu`, `Sigmoid`, `Sqrt`, `Pow`, `Identity`.
  - `GlobalAveragePool`, `AveragePool`, nearest `Resize` (integer-scale fast path),
    `Concat`, `MatMul` (NumPy-style batch broadcasting), `Softmax`, `Transpose`,
    `ReduceMean`, `Reshape`, `Shape`, `Slice`, `Squeeze`, `Unsqueeze`.
- CLI: `inspect`, `run` with `--repeat`, `--profile` (per-op and per-node timings),
  `--trace` (shape trace in debug builds), `--dump` for intermediate tensors.

The exact operator set needed by the PP-OCRv5 detection and recognition graphs is
covered (27 op types).

## Build and test

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood test          # 10 unit tests: parser, optimizer, kernels
blood check
blood lint
blood build bloodonnx.main --opt 3 --lto thin -o bloodonnx
./bloodonnx inspect /path/to/models/det.onnx
```

## CLI

```sh
# Inspect an ONNX model after optimisation
./bloodonnx inspect models/det.onnx

# Run a model on raw float32 input (row-major NCHW)
./bloodonnx run models/en.onnx 1,3,48,320 input.f32 output.f32 --repeat 3

# Per-operator profile
./bloodonnx run models/det.onnx 1,3,608,960 input.f32 --profile

# Dump intermediate tensors (requires adding their names as graph outputs or using
# a debug copy of the model)
./bloodonnx run model_dbg.onnx 1,3,48,320 input.f32 --dump /tmp/out --names Slice.5,fetch_name_0
```

The CLI reports `parse`, `compile` and average `run` time in milliseconds.

## Benchmarks

The models are Apache-2.0 PP-OCRv5 mobile models from PaddleOCR; they are not
included in this repository. Download the Hemoglyph model pack (or use any matching
ONNX files) and pass the directory:

```sh
# Per-model parity and timing vs ONNX Runtime
python3 tools/model_parity.py /path/to/models ./bloodonnx

# End-to-end page benchmark (detection + grouped recognition, real page image)
python3 tools/page_bench.py page.png /path/to/models ./bloodonnx
```

Development dependencies for scripts: `numpy`, `onnxruntime`, `opencv-python-headless`.

## Repository layout

| File | Role |
| --- | --- |
| `src/onnx.blood` | protobuf reader and ONNX IR types |
| `src/tensor.blood` | dense `f32`/`i64` tensors, shapes, strides |
| `src/kernels.blood` | elementwise, activation, BN, pooling, epilogue |
| `src/conv.blood` | Conv / ConvTranspose kernels and fast paths |
| `src/ops_misc.blood` | MatMul, Transpose, Reshape, Slice, Softmax, ReduceMean, Resize, Concat |
| `src/opt.blood` | graph optimisation: bias folding, affine/HardSwish epilogue fusion |
| `src/exec.blood` | compiled model, execution loop, profiling |
| `src/main.blood` | CLI |
| `src/tests.blood` | unit tests |
| `tools/model_parity.py`, `tools/page_bench.py` | reproducible benchmarks |

## Limitations and next steps

- No multi-threading yet; all execution is single-threaded.
- No WebAssembly build yet (the CPU-only code is portable Blood; wasm build is next).
- SLANet/control-flow ops (`Loop`, `If`, `Range`, `Gather`, `Full`, `SetValue`, …)
  are not implemented yet; this runtime currently targets detection + recognition.
- Inference only; no training/optimizer graphs, external tensor data, INT8/quantized
  ops, FP16/BF16, complex/string tensors, or 1D/3D convolutions.
- Conv epilogue fusion is specific to scalar affine + HardSwish chains; SE-style
  gated blocks (`Conv × HardSigmoid(Conv)`) remain separate ops.
- Remaining speed gap to ONNX Runtime (~2×) is mostly in 3×3 convolutions and
  `ConvTranspose`; next steps are multi-threaded output-plane parallelism, wider
  GEMM microkernels and cache-blocked im2col.
- Integration plan: add a `bloodonnx` backend behind Hemoglyph's
  `src/infer.blood` interface so the OCR pipeline, CLI and wasm API keep the same
  model pack and output while using this runtime.

## Licence

MIT; see [`LICENSE`](LICENSE). The ONNX models used for testing are Apache-2.0
PP-OCRv5 models from PaddleOCR and are not part of this repository.
