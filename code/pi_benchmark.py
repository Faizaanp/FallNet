# pi_benchmark.py — Comprehensive Raspberry Pi 4 (Cortex-A72) Edge Benchmark Suite
#
# Run:
#   python3 pi_benchmark.py --trials 1000 --warmup 100 --out pi_benchmark_results.json
#   python3 pi_benchmark.py --target_freq_mhz 1500 --out pi_benchmark_1500mhz.json
#
# Features (addressing Reviewer 2 & 3 hardware/quantization requirements):
#   1. Benchmarks True Manual-GRU models (86.5% INT8 weights) alongside Legacy v1 models,
#      QAT (Hybrid CNN-only & Full Manual-GRU) models, and Scaled/Baseline FP32 & INT8 variants.
#   2. Single-thread (intra_op_num_threads=1) vs Multi-thread (4 threads) comparison, plus
#      cold-start session initialization latency, real-time duty cycle (%), throughput (win/s),
#      process memory footprint (VmRSS/VmHWM), and per-window energy estimates (mJ).
#   3. End-to-end wearable streaming pipeline benchmark: raw 3-axis window (1, 80, 3) ->
#      4th vector-magnitude channel ||a||_2 -> z-score normalization -> ORT 1T inference ->
#      sigmoid probability -> 2-consecutive-window (n=2) alarm state machine.
#   4. Zero-copy ORT IOBinding timing (isolating kernel execution from Python/NumPy copies).
#   5. Per-operator ORT profiling (time spent in Conv/Gemm/QuantizeLinear/DequantizeLinear/GRU/LSTM).
#   6. Pi-vs-Host numerical and decision-agreement verification + on-device Window & Trial-level (n=2)
#      Test F1, Sensitivity, Specificity, Accuracy, and False Alarms/hour.
#   7. Hardware telemetry: CPU frequency, vcgencmd get_throttled, temperature, and optional
#      TFLite (XNNPACK) cross-runtime benchmark if tflite_runtime is installed.

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
import subprocess
import time

import numpy as np
import onnx
import onnxruntime as ort

STRIDE_INTERVAL_MS = 2000.0  # 4.0s window (80 samples @ 20 Hz) with 50% overlap -> 2.0s stride
PI4_CORE_ACTIVE_POWER_W = 1.5  # Typical incremental single Cortex-A72 core active power (W)
PI4_BOARD_ACTIVE_POWER_W = 3.8  # Typical Raspberry Pi 4B board active power under 1T load (W)


def read_process_memory_mb() -> dict:
    """Read current RSS (VmRSS) and peak high-water mark (VmHWM) in MB from /proc/self/status on Linux."""
    mem = {"rss_mb": None, "peak_rss_mb": None}
    try:
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        mem["rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
                    elif line.startswith("VmHWM:"):
                        mem["peak_rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return mem


def read_telemetry() -> dict:
    """Read CPU frequency (MHz), throttling bitmask, SoC temperature, and process RSS on Raspberry Pi."""
    telemetry = {
        "freq_mhz": None,
        "throttled_hex": None,
        "throttled_occurred": False,
        "temp_c": None,
        **read_process_memory_mb(),
    }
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

    t_init0 = time.perf_counter()
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    session_init_ms = (time.perf_counter() - t_init0) * 1000.0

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
    mean_ms = float(np.mean(lat))
    return {
        "mean_ms": mean_ms,
        "std_ms": float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "min_ms": float(np.min(lat)),
        "max_ms": float(np.max(lat)),
        "used_iobinding": io_ok,
        "session_init_ms": round(session_init_ms, 3),
        "duty_cycle_pct": round(100.0 * mean_ms / STRIDE_INTERVAL_MS, 5),
        "throughput_wps": round(1000.0 / max(1e-9, mean_ms), 1),
    }


def benchmark_dsp_overhead(X_raw3: np.ndarray, mean: np.ndarray, std: np.ndarray,
                           n_warmup: int = 100, n_trials: int = 1000) -> dict:
    """Measure standalone DSP preprocessing + postprocessing latency (ms) per 4-s window (1, 80, 3)."""
    inv_std = (1.0 / (std + 1e-8)).astype(np.float32)
    mean_f32 = mean.astype(np.float32)
    raw_samples = [np.ascontiguousarray(X_raw3[i % len(X_raw3): (i % len(X_raw3)) + 1], dtype=np.float32)
                   for i in range(max(n_warmup, n_trials))]

    consec = 0
    for i in range(n_warmup):
        rw = raw_samples[i]
        mag = np.sqrt(np.sum(rw * rw, axis=2, keepdims=True))
        x4 = np.concatenate([rw, mag], axis=2)
        _ = (x4 - mean_f32) * inv_std
        prob = 1.0 / (1.0 + math.exp(-0.1))
        consec = (consec + 1) if (prob >= 0.5) else 0

    lats = []
    for i in range(n_trials):
        rw = raw_samples[i]
        t0 = time.perf_counter()
        mag = np.sqrt(np.sum(rw * rw, axis=2, keepdims=True))
        x4 = np.concatenate([rw, mag], axis=2)
        _ = (x4 - mean_f32) * inv_std
        prob = 1.0 / (1.0 + math.exp(-0.1))
        consec = (consec + 1) if (prob >= 0.5) else 0
        _ = consec >= 2
        t1 = time.perf_counter()
        lats.append((t1 - t0) * 1000.0)

    lat = np.asarray(lats, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(lat)),
        "std_ms": float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
    }


def benchmark_e2e_pipeline(model_path: str, X_raw3: np.ndarray, mean: np.ndarray, std: np.ndarray,
                           n_warmup: int = 100, n_trials: int = 1000) -> dict:
    """Benchmark complete end-to-end wearable streaming step on 1 thread for a single (1, 80, 3) window:
      1. Compute vector magnitude ||a||_2 = sqrt(ax^2 + ay^2 + az^2) and concatenate -> (1, 80, 4)
      2. Apply z-score normalization (x - mean) / (std + 1e-8)
      3. Run ONNX Runtime 1-thread inference
      4. Apply logistic sigmoid p = 1/(1 + exp(-z)) and update 2-consecutive-window (n=2) alarm counter.
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    inv_std = (1.0 / (std + 1e-8)).astype(np.float32)
    mean_f32 = mean.astype(np.float32)
    raw_samples = [np.ascontiguousarray(X_raw3[i % len(X_raw3): (i % len(X_raw3)) + 1], dtype=np.float32)
                   for i in range(max(n_warmup, n_trials))]

    consec_count = 0
    for i in range(n_warmup):
        rw = raw_samples[i]
        mag = np.sqrt(np.sum(rw * rw, axis=2, keepdims=True))
        x4 = np.concatenate([rw, mag], axis=2)
        x_norm = (x4 - mean_f32) * inv_std
        out = sess.run(None, {input_name: x_norm})
        logit = float(out[0].ravel()[0])
        prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
        consec_count = (consec_count + 1) if (prob >= 0.5) else 0

    gc.collect()
    latencies = []
    alarms_triggered = 0
    for i in range(n_trials):
        rw = raw_samples[i]
        t0 = time.perf_counter()
        mag = np.sqrt(np.sum(rw * rw, axis=2, keepdims=True))
        x4 = np.concatenate([rw, mag], axis=2)
        x_norm = (x4 - mean_f32) * inv_std
        out = sess.run(None, {input_name: x_norm})
        logit = float(out[0].ravel()[0])
        prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
        consec_count = (consec_count + 1) if (prob >= 0.5) else 0
        if consec_count == 2:
            alarms_triggered += 1
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    lat = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(lat)),
        "std_ms": float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "alarms_triggered": int(alarms_triggered),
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


def _run_events_seq(pred_seq: list[int], n: int = 2) -> int:
    """Count maximal consecutive positive runs of length >= n (matches fallnet.evaluate._run_events)."""
    ev, run = 0, 0
    for p in pred_seq:
        run = run + 1 if p else 0
        if run == n:
            ev += 1
    return ev


def verify_predictions(model_path: str, X_test: np.ndarray, y_test: np.ndarray | None,
                       host_ref: dict | None, trial_meta: dict | None = None) -> dict:
    """Evaluate window-level and trial-level (n=2) metrics on Pi and compare against host reference logits."""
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

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    preds = (probs >= 0.5).astype(int)
    out = {}
    if y_test is not None:
        y = y_test.astype(int)
        tp = int(((preds == 1) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        prec = tp / max(1, tp + fp)
        out["pi_test_f1"] = round(2 * prec * sens / max(1e-9, prec + sens), 4)
        out["pi_test_sens"] = round(sens, 4)
        out["pi_test_spec"] = round(spec, 4)
        out["pi_test_acc"] = round((tp + tn) / len(y), 4)

        # On-device Trial-Level (n=2 consecutive windows) verification if trial_meta is present
        if trial_meta is not None and "trial" in trial_meta and "widx" in trial_meta:
            trials = trial_meta["trial"]
            widxs = trial_meta["widx"]
            by_trial = defaultdict(list)
            for idx in range(min(len(y), len(trials))):
                by_trial[str(trials[idx])].append((int(widxs[idx]), int(y[idx]), int(preds[idx])))

            t_tp = t_tn = t_fp = t_fn = 0
            adl_events = 0
            adl_trials = []
            for tid, items in by_trial.items():
                items.sort(key=lambda x: x[0])
                y_true_t = 1 if any(it[1] == 1 for it in items) else 0
                p_seq = [it[2] for it in items]
                if len(p_seq) >= 2:
                    ev = _run_events_seq(p_seq, n=2)
                    y_pred_t = 1 if ev > 0 else 0
                else:
                    y_pred_t = 1 if any(p_seq) else 0
                    ev = y_pred_t

                if y_true_t == 1 and y_pred_t == 1:
                    t_tp += 1
                elif y_true_t == 0 and y_pred_t == 0:
                    t_tn += 1
                elif y_true_t == 0 and y_pred_t == 1:
                    t_fp += 1
                else:
                    t_fn += 1

                if y_true_t == 0:
                    adl_events += ev
                    adl_trials.append(tid)

            n_trials_tot = max(1, t_tp + t_tn + t_fp + t_fn)
            t_sens = t_tp / max(1, t_tp + t_fn)
            t_spec = t_tn / max(1, t_tn + t_fp)
            t_prec = t_tp / max(1, t_tp + t_fp)
            t_f1 = 2 * t_prec * t_sens / max(1e-9, t_prec + t_sens)
            out["pi_trial_acc"] = round((t_tp + t_tn) / n_trials_tot, 4)
            out["pi_trial_f1"] = round(t_f1, 4)
            out["pi_trial_sens"] = round(t_sens, 4)
            out["pi_trial_spec"] = round(t_spec, 4)
            if "ts_keys" in trial_meta and "ts_vals" in trial_meta:
                ts_map = dict(zip([str(k) for k in trial_meta["ts_keys"]],
                                  [float(v) for v in trial_meta["ts_vals"]]))
                adl_hours = sum(ts_map.get(t, 0.0) for t in adl_trials) / 3600.0
                if adl_hours > 0:
                    out["pi_trial_fa_per_hour"] = round(adl_events / adl_hours, 4)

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
                "std_ms": float(np.std(lats, ddof=1)) if len(lats) > 1 else 0.0,
                "p95_ms": float(np.percentile(lats, 95)),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 ONNX & TFLite Benchmark Suite")
    parser.add_argument("--data", "--x_test", dest="data", default="X_test_sisfall.npy", help="Path to X_test_sisfall.npy")
    parser.add_argument("--labels", "--y_test", dest="labels", default="y_test_sisfall.npy", help="Path to y_test_sisfall.npy")
    parser.add_argument("--trial_meta", default="test_trial_meta.npz", help="Path to test_trial_meta.npz for trial-level (n=2) metrics")
    parser.add_argument("--raw_sample", default="X_raw3_sample.npy", help="Path to X_raw3_sample.npy (256, 80, 3) for E2E streaming benchmark")
    parser.add_argument("--norm_stats", default="norm_stats.npz", help="Path to norm_stats.npz (mean, std)")
    parser.add_argument("--models_dir", default=".", help="Directory containing ONNX models")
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
        print(f"Error: {args.data} (or {data_file}) not found. Copy files from to_put_on_pi/ folder.")
        return

    labels_file = find_file(args.labels)
    host_ref_file = find_file(args.host_ref)
    trial_meta_file = find_file(args.trial_meta)
    raw_sample_file = find_file(args.raw_sample)
    norm_stats_file = find_file(args.norm_stats)

    X_test = np.load(data_file)
    y_test = np.load(labels_file) if os.path.exists(labels_file) else None
    host_ref = dict(np.load(host_ref_file)) if os.path.exists(host_ref_file) else None
    trial_meta = dict(np.load(trial_meta_file, allow_pickle=False)) if os.path.exists(trial_meta_file) else None

    if os.path.exists(norm_stats_file):
        ns = np.load(norm_stats_file)
        norm_mean = ns["mean"].reshape(1, 1, 4).astype(np.float32)
        norm_std = ns["std"].reshape(1, 1, 4).astype(np.float32)
    else:
        norm_mean = np.zeros((1, 1, 4), dtype=np.float32)
        norm_std = np.ones((1, 1, 4), dtype=np.float32)

    if os.path.exists(raw_sample_file):
        X_raw3 = np.load(raw_sample_file).astype(np.float32)
    else:
        # Reconstruct raw 3-axis sample from X_test and norm_stats
        X_raw3 = np.ascontiguousarray(
            (X_test[:min(256, len(X_test))] * (norm_std + 1e-8) + norm_mean)[:, :, :3],
            dtype=np.float32,
        )

    print(f"Loaded X_test: {X_test.shape} ({X_test.nbytes / 1024:.1f} KB) from {data_file}")
    if trial_meta is not None:
        print(f"Loaded trial metadata: {len(set(trial_meta['trial']))} test trials from {trial_meta_file}")

    dsp_stats = benchmark_dsp_overhead(X_raw3, norm_mean, norm_std, n_warmup=args.warmup, n_trials=args.trials)
    print(f"Standalone DSP + Postproc Overhead (1T): {dsp_stats['mean_ms']:.4f} ± {dsp_stats['std_ms']:.4f} ms "
          f"(P95={dsp_stats['p95_ms']:.4f} ms)")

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
        # Architectural Baselines & Scaled Variants (Table V — FP32 & Static INT8 QOp)
        "FallNet-S (~10.7K)":                  "fallnet_S.onnx",
        "FallNet-S INT8 (QOp)":                "fallnet_S_int8_qop.onnx",
        "FallNet-XS (~5.2K)":                  "fallnet_XS.onnx",
        "FallNet-XS INT8 (QOp)":               "fallnet_XS_int8_qop.onnx",
        "BaselineCNN (~18.4K)":                "baseline_cnn.onnx",
        "BaselineCNN INT8 (QOp)":              "baseline_cnn_int8_qop.onnx",
        "CNN-BiLSTM (~17.6K)":                 "cnn_lstm.onnx",
    }

    results = {
        "telemetry": telem_start,
        "benchmarks": {},
        "op_profiling_ms": {},
        "streaming_analysis": {
            "window_duration_s": 4.0,
            "stride_duration_s": 2.0,
            "stride_interval_ms": STRIDE_INTERVAL_MS,
            "sampling_rate_hz": 20,
            "consecutive_windows_n": 2,
            "pi4_core_active_power_w": PI4_CORE_ACTIVE_POWER_W,
            "pi4_board_active_power_w": PI4_BOARD_ACTIVE_POWER_W,
            "dsp_preproc_postproc_ms": dsp_stats,
            "models": {},
        },
    }

    for name, rel_path in MODELS.items():
        path = find_file(rel_path)
        if not os.path.exists(path):
            continue
        file_kb, weight_kb = get_model_size_info(path)
        print(f"\nBenchmarking {name} ({file_kb:.1f} KB file, {weight_kb:.1f} KB weights)...")
        b1 = benchmark_session(path, X_test, threads=1, n_warmup=args.warmup, n_trials=args.trials)
        b4 = benchmark_session(path, X_test, threads=4, n_warmup=args.warmup, n_trials=args.trials)
        e2e = benchmark_e2e_pipeline(path, X_raw3, norm_mean, norm_std, n_warmup=args.warmup, n_trials=args.trials)
        ver = verify_predictions(path, X_test, y_test, host_ref, trial_meta=trial_meta)
        prof = profile_operator_breakdown(path, X_test, threads=1, runs=min(50, max(10, args.trials)))
        mem_info = read_process_memory_mb()

        duty_cycle_1t_pct = round(100.0 * b1["mean_ms"] / STRIDE_INTERVAL_MS, 5)
        throughput_1t_wps = round(1000.0 / max(1e-9, b1["mean_ms"]), 1)
        e2e_overhead_ms = round(max(dsp_stats["mean_ms"], e2e["mean_ms"] - b1["mean_ms"]), 4)
        est_energy_mj_pi4 = round(b1["mean_ms"] * PI4_CORE_ACTIVE_POWER_W, 4)
        est_energy_board_mj_pi4 = round(b1["mean_ms"] * PI4_BOARD_ACTIVE_POWER_W, 4)

        results["benchmarks"][name] = {
            "file_kb": file_kb,
            "weight_kb": weight_kb,
            "threads_1": b1,
            "threads_4": b4,
            "session_init_ms": b1["session_init_ms"],
            "init_ms": b1["session_init_ms"],
            "duty_cycle_1t_pct": duty_cycle_1t_pct,
            "throughput_1t_wps": throughput_1t_wps,
            "est_energy_mj_pi4": est_energy_mj_pi4,
            "est_energy_board_mj_pi4": est_energy_board_mj_pi4,
            "e2e_1t_mean_ms": round(e2e["mean_ms"], 4),
            "e2e_1t_std_ms": round(e2e["std_ms"], 4),
            "e2e_1t_p95_ms": round(e2e["p95_ms"], 4),
            "e2e_1t_p99_ms": round(e2e["p99_ms"], 4),
            "e2e_overhead_ms": e2e_overhead_ms,
            "rss_mb": mem_info["rss_mb"],
            "peak_rss_mb": mem_info["peak_rss_mb"],
            **ver,
        }
        results["op_profiling_ms"][name] = prof
        results["streaming_analysis"]["models"][name] = {
            "kernel_1t_mean_ms": round(b1["mean_ms"], 4),
            "e2e_1t_mean_ms": round(e2e["mean_ms"], 4),
            "e2e_1t_p99_ms": round(e2e["p99_ms"], 4),
            "e2e_overhead_ms": e2e_overhead_ms,
            "duty_cycle_1t_pct": duty_cycle_1t_pct,
            "e2e_duty_cycle_1t_pct": round(100.0 * e2e["mean_ms"] / STRIDE_INTERVAL_MS, 5),
            "throughput_1t_wps": throughput_1t_wps,
            "realtime_headroom_x": round(STRIDE_INTERVAL_MS / max(1e-9, e2e["mean_ms"]), 1),
            "est_energy_mj_pi4": est_energy_mj_pi4,
        }
        print(f"  1T: {b1['mean_ms']:.3f} ± {b1['std_ms']:.3f} ms (P95={b1['p95_ms']:.3f}, P99={b1['p99_ms']:.3f}) | "
              f"E2E: {e2e['mean_ms']:.3f} ms | Duty: {duty_cycle_1t_pct:.4f}% | {throughput_1t_wps:.0f} win/s")
        print(f"  4T: {b4['mean_ms']:.3f} ± {b4['std_ms']:.3f} ms (P95={b4['p95_ms']:.3f}, P99={b4['p99_ms']:.3f}) | "
              f"Init: {b1['session_init_ms']:.2f} ms | Energy: ~{est_energy_mj_pi4:.3f} mJ")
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
