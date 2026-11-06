# pi_benchmark.py — Comprehensive Raspberry Pi 4 (Cortex-A72) Edge Benchmark Suite
#
# Run:
#   python3 pi_benchmark.py --trials 1000 --warmup 100 --out pi_benchmark_results.json
#   python3 pi_benchmark.py --target_freq_mhz 1500 --out pi_benchmark_1500mhz.json
#
# Features (addressing Reviewer 2 & 3 hardware/quantization requirements):
#   1. Benchmarks True Manual-GRU models (86.5% INT8 weights) alongside Legacy v1 models
#      and QAT (Hybrid CNN-only & Full Manual-GRU) models.
#   2. Single-thread (intra_op_num_threads=1) vs Multi-thread (4 threads) comparison.
#   3. Zero-copy ORT IOBinding timing (isolating kernel execution from Python/NumPy copies).
#   4. Per-operator ORT profiling (time spent in Conv/Gemm/QuantizeLinear/DequantizeLinear/GRU).
#   5. Pi-vs-Host numerical and decision-agreement verification + on-device Test F1/Sensitivity.
#   6. Hardware telemetry: CPU frequency, vcgencmd get_throttled, temperature, and optional
#      TFLite (XNNPACK) cross-runtime benchmark if tflite_runtime is installed.

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
import subprocess
import time

import numpy as np
import onnx
import onnxruntime as ort


def read_telemetry() -> dict:
    """Read CPU frequency (MHz), throttling bitmask, and SoC temperature on Raspberry Pi."""
    telemetry = {"freq_mhz": None, "throttled_hex": None, "throttled_occurred": False, "temp_c": None}
    try:
        res = subprocess.run(["vcgencmd", "measure_clock", "arm"], capture_output=True, text=True, timeout=2)
        telemetry["freq_mhz"] = round(int(res.stdout.strip().split("=")[1]) / 1e6, 1)
    except Exception:
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
                telemetry["freq_mhz"] = round(int(f.read().strip()) / 1000.0, 1)
        except Exception:
            pass

    try:
        res = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
        hex_val = res.stdout.strip().split("=")[1]
        telemetry["throttled_hex"] = hex_val
        telemetry["throttled_occurred"] = int(hex_val, 16) != 0
    except Exception:
        pass

    try:
        res = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=2)
        telemetry["temp_c"] = float(res.stdout.strip().replace("temp=", "").replace("'C", ""))
    except Exception:
        pass
    return telemetry


def configure_cpu_clock(gov: str = "performance", target_freq_mhz: int | None = None):
    """Set scaling governor and optional max frequency (e.g., 1500 MHz stock vs 1800 MHz OC)."""
    try:
        for i in range(4):
            base = f"/sys/devices/system/cpu/cpu{i}/cpufreq"
            if os.path.exists(f"{base}/scaling_governor"):
                subprocess.run(f"echo {gov} | sudo tee {base}/scaling_governor > /dev/null", shell=True)
            if target_freq_mhz is not None and os.path.exists(f"{base}/scaling_max_freq"):
                khz = int(target_freq_mhz * 1000)
                subprocess.run(f"echo {khz} | sudo tee {base}/scaling_max_freq > /dev/null", shell=True)
    except Exception as e:
        print(f"Warning: could not configure CPU governor/frequency: {e}")


def get_model_size_info(model_path: str):
    """Return (file_kb, weight_kb) from ONNX initializers."""
    file_bytes = os.path.getsize(model_path)
    m = onnx.load(model_path)
    weight_bytes = sum(len(init.raw_data) for init in m.graph.initializer if init.raw_data)
    return file_bytes / 1024.0, weight_bytes / 1024.0


def benchmark_session(model_path: str, X_test: np.ndarray, threads: int = 1,
                      n_warmup: int = 100, n_trials: int = 1000, use_iobinding: bool = True) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # Pre-slice contiguous float32 single-window buffers
    samples = [np.ascontiguousarray(X_test[i % len(X_test): (i % len(X_test)) + 1], dtype=np.float32)
               for i in range(max(n_warmup, n_trials))]

    io_ok = False
    if use_iobinding and hasattr(sess, "io_binding"):
        try:
            io_binding = sess.io_binding()
            ort_in = ort.OrtValue.ortvalue_from_numpy(samples[0], "cpu", 0)
            io_binding.bind_ortvalue_input(input_name, ort_in)
            io_binding.bind_output(output_name, "cpu")
            sess.run_with_iobinding(io_binding)
            io_ok = True
        except Exception:
            io_ok = False

    # Warmup (>= 100 runs)
    for i in range(n_warmup):
        if io_ok:
            ort_in = ort.OrtValue.ortvalue_from_numpy(samples[i], "cpu", 0)
            io_binding.bind_ortvalue_input(input_name, ort_in)
            sess.run_with_iobinding(io_binding)
        else:
            sess.run(None, {input_name: samples[i]})

    gc.collect()

    latencies = []
    for i in range(n_trials):
        if io_ok:
            ort_in = ort.OrtValue.ortvalue_from_numpy(samples[i], "cpu", 0)
            io_binding.bind_ortvalue_input(input_name, ort_in)
            t0 = time.perf_counter()
            sess.run_with_iobinding(io_binding)
            t1 = time.perf_counter()
        else:
            s = samples[i]
            t0 = time.perf_counter()
            sess.run(None, {input_name: s})
            t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    lat = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(lat)),
        "std_ms": float(np.std(lat, ddof=1)),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "min_ms": float(np.min(lat)),
        "max_ms": float(np.max(lat)),
        "used_iobinding": io_ok,
    }


def profile_operator_breakdown(model_path: str, X_test: np.ndarray, threads: int = 1, runs: int = 50) -> dict:
    """Measure per-operator execution time (ms/inference) using ORT's built-in profiler."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_profiling = True
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    for i in range(runs):
        sess.run(None, {inp: X_test[i % len(X_test): (i % len(X_test)) + 1].astype(np.float32)})
    prof_file = sess.end_profiling()
    try:
        with open(prof_file, "r", encoding="utf-8") as f:
            events = json.load(f)
    finally:
        if os.path.exists(prof_file):
            os.remove(prof_file)
    by_op = defaultdict(float)
    for e in events:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            op = e.get("args", {}).get("op_name", "unknown")
            by_op[op] += e.get("dur", 0.0) / 1000.0
    return {k: round(v / runs, 4) for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])}


def verify_predictions(model_path: str, X_test: np.ndarray, y_test: np.ndarray | None,
                       host_ref: dict | None) -> dict:
    """Evaluate test accuracy/F1 on Pi and compare against host reference logits."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    inp_obj = sess.get_inputs()[0]
    inp_name = inp_obj.name

    # Determine if dynamic batching can be used (avoids 5,953 individual python-to-C++ calls)
    b_dim = inp_obj.shape[0] if inp_obj.shape and len(inp_obj.shape) > 0 else None
    can_batch = (b_dim is None or isinstance(b_dim, str) or b_dim == -1 or b_dim > 1)

    if can_batch:
        bs = 256
        chunks = []
        for i in range(0, len(X_test), bs):
            out = sess.run(None, {inp_name: X_test[i:i + bs].astype(np.float32)})[0]
            chunks.append(out.ravel())
        logits = np.concatenate(chunks).astype(np.float64)
    else:
        logits = np.array([float(sess.run(None, {inp_name: X_test[i:i + 1].astype(np.float32)})[0].ravel()[0])
                           for i in range(len(X_test))], dtype=np.float64)

    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    out = {}
    if y_test is not None:
        y = y_test.astype(int)
        tp = int(((preds == 1) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        sens = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        out["pi_test_f1"] = round(2 * prec * sens / max(1e-9, prec + sens), 4)
        out["pi_test_sens"] = round(sens, 4)
        out["pi_test_acc"] = round((tp + tn) / len(y), 4)
    bname = os.path.basename(model_path)
    if host_ref and bname in host_ref:
        ref = host_ref[bname]
        n = min(len(ref), len(logits))
        out["max_abs_logit_diff_vs_host"] = float(np.abs(logits[:n] - ref[:n]).max())
        out["host_decision_agreement"] = float(((logits[:n] >= 0) == (ref[:n] >= 0)).mean())
    return out


def benchmark_tflite_optional(X_test: np.ndarray, models_dir: str = ".", n_warmup: int = 100, n_trials: int = 1000) -> dict:
    """If tflite_runtime or tensorflow is installed and .tflite files exist, benchmark XNNPACK."""
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        try:
            import tensorflow as tf
            tflite = tf.lite
        except ImportError:
            return {}
    out = {}
    for name, fname in [("TFLite FP32", "model_fp32.tflite"), ("TFLite INT8", "model_int8.tflite")]:
        cand = os.path.join(models_dir, fname) if not os.path.exists(fname) else fname
        if not os.path.exists(cand):
            continue
        for threads in (1, 4):
            interp = tflite.Interpreter(model_path=cand, num_threads=threads)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            in_idx = in_det["index"]
            in_dtype = in_det["dtype"]
            scale, zp = in_det.get("quantization", (0.0, 0))
            for i in range(n_warmup):
                x = X_test[i % len(X_test): (i % len(X_test)) + 1]
                if in_dtype != np.float32 and scale > 0:
                    x = np.clip(np.round(x / scale + zp), -128, 127).astype(in_dtype)
                else:
                    x = x.astype(in_dtype)
                interp.set_tensor(in_idx, x)
                interp.invoke()
            lats = []
            for i in range(n_trials):
                x = X_test[i % len(X_test): (i % len(X_test)) + 1]
                if in_dtype != np.float32 and scale > 0:
                    x = np.clip(np.round(x / scale + zp), -128, 127).astype(in_dtype)
                else:
                    x = x.astype(in_dtype)
                t0 = time.perf_counter()
                interp.set_tensor(in_idx, x)
                interp.invoke()
                lats.append((time.perf_counter() - t0) * 1000.0)
            out[f"{name} ({threads}T)"] = {
                "mean_ms": float(np.mean(lats)),
                "std_ms": float(np.std(lats, ddof=1)),
                "p95_ms": float(np.percentile(lats, 95)),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 ONNX & TFLite Benchmark Suite")
    parser.add_argument("--data", "--x_test", dest="data", default="X_test_sisfall.npy", help="Path to X_test_sisfall.npy")
    parser.add_argument("--labels", "--y_test", dest="labels", default="y_test_sisfall.npy", help="Path to y_test_sisfall.npy")
    parser.add_argument("--models_dir", default=".", help="Directory containing ONNX models (e.g. ./seed42)")
    parser.add_argument("--host_ref", default="host_reference_logits.npz", help="Host reference logits")
    parser.add_argument("--warmup", type=int, default=100, help="Warmup iterations (>= 100)")
    parser.add_argument("--trials", type=int, default=1000, help="Timed benchmark iterations")
    parser.add_argument("--target_freq_mhz", type=int, default=None, help="Optional CPU max clock (e.g., 1500 or 1800)")
    parser.add_argument("--out", default="pi_benchmark_results.json", help="Output JSON path")
    args = parser.parse_args()

    configure_cpu_clock("performance", args.target_freq_mhz)
    telem_start = read_telemetry()
    print("=" * 78)
    print(" Raspberry Pi 4 Model B (Cortex-A72) Benchmark Suite")
    print(f" Clock: {telem_start['freq_mhz']} MHz | Throttled: {telem_start['throttled_hex']} | Temp: {telem_start['temp_c']}°C")
    print("=" * 78)

    def find_file(p):
        if os.path.exists(p):
            return p
        cand = os.path.join(args.models_dir, p)
        if os.path.exists(cand):
            return cand
        cand = os.path.join(args.models_dir, os.path.basename(p))
        if os.path.exists(cand):
            return cand
        return p

    data_file = find_file(args.data)
    if not os.path.exists(data_file):
        print(f"Error: {args.data} (or {data_file}) not found. Copy files from Kaggle's to_put_on_pi/ folder.")
        return

    labels_file = find_file(args.labels)
    host_ref_file = find_file(args.host_ref)

    X_test = np.load(data_file)
    y_test = np.load(labels_file) if os.path.exists(labels_file) else None
    host_ref = dict(np.load(host_ref_file)) if os.path.exists(host_ref_file) else None
    print(f"Loaded X_test: {X_test.shape} ({X_test.nbytes / 1024:.1f} KB) from {data_file}")

    MODELS = {
        "True FP32 (ManualBiGRU)":             "fallnet_manual_fp32.onnx",
        "True INT8 Static (QOp Per-Tensor)":   "fallnet_manual_int8_qop.onnx",
        "True INT8 Static (QOp Per-Channel)":  "fallnet_manual_int8_qop_pc.onnx",
        "True INT8 Static (QDQ Per-Channel)":  "fallnet_manual_int8_qdq_pc.onnx",
        "True INT8-DR (Dynamic)":              "fallnet_manual_int8dr.onnx",
        "Hybrid QAT-INT8 (CNN-only)":          "qat_cnn_only_s0_int8.onnx",
        "Full QAT-INT8 (ManualBiGRU)":         "qat_full_manual_s0_int8.onnx",
        "Legacy FP32 (v1, Native GRU)":        "fallnet_preprocessed.onnx",
        "Legacy INT8 Static (v1, FP32 GRU)":   "fallnet_int8.onnx",
        "Legacy INT8-DR (v1, FP32 GRU)":       "fallnet_int8dr.onnx",
        # Architectural Baselines & Scaled Variants (Table V)
        "FallNet-S (~10.7K)":                  "fallnet_S.onnx",
        "FallNet-XS (~5.2K)":                  "fallnet_XS.onnx",
        "BaselineCNN (~18.4K)":                "baseline_cnn.onnx",
        "CNN-BiLSTM (~17.6K)":                 "cnn_lstm.onnx",
    }

    results = {"telemetry": telem_start, "benchmarks": {}, "op_profiling_ms": {}}
    for name, rel_path in MODELS.items():
        path = find_file(rel_path)
        if not os.path.exists(path):
            continue
        file_kb, weight_kb = get_model_size_info(path)
        print(f"\nBenchmarking {name} ({file_kb:.1f} KB file, {weight_kb:.1f} KB weights)...")
        b1 = benchmark_session(path, X_test, threads=1, n_warmup=args.warmup, n_trials=args.trials)
        b4 = benchmark_session(path, X_test, threads=4, n_warmup=args.warmup, n_trials=args.trials)
        ver = verify_predictions(path, X_test, y_test, host_ref)
        prof = profile_operator_breakdown(path, X_test, threads=1, runs=50)
        results["benchmarks"][name] = {
            "file_kb": file_kb,
            "weight_kb": weight_kb,
            "threads_1": b1,
            "threads_4": b4,
            **ver,
        }
        results["op_profiling_ms"][name] = prof
        print(f"  1T: {b1['mean_ms']:.3f} ± {b1['std_ms']:.3f} ms (P95={b1['p95_ms']:.3f}, P99={b1['p99_ms']:.3f})")
        print(f"  4T: {b4['mean_ms']:.3f} ± {b4['std_ms']:.3f} ms (P95={b4['p95_ms']:.3f}, P99={b4['p99_ms']:.3f})")
        if ver:
            print(f"  Verification: {ver}")
        print(f"  Top ops (1T ms): {dict(list(prof.items())[:4])}")

    tfl = benchmark_tflite_optional(X_test, models_dir=args.models_dir, n_warmup=args.warmup, n_trials=args.trials)
    if tfl:
        results["tflite_xnnpack"] = tfl
        print("\nTFLite (XNNPACK) results:", tfl)

    results["telemetry_end"] = read_telemetry()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete benchmark results to {args.out}")


if __name__ == "__main__":
    main()
