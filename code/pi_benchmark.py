# pi_benchmark.py — Comprehensive Raspberry Pi 4 (Cortex-A72) Benchmark Suite
#
# Run:  python3 pi_benchmark.py [--threads 1,4] [--warmup 100] [--trials 1000]
#
# Supports:
#   1. Both True Manual GRU models and Legacy models for direct comparison
#   2. Multi-threading comparison: 1 thread (strict MCU/embedded edge) vs 4 threads
#   3. Hardware telemetry: CPU clock, throttling status (vcgencmd get_throttled), temperature
#   4. High-resolution latency measurement (time.perf_counter)
#   5. Analytical weight and activation memory tracking
#   6. Operator profiling option via ORT

import argparse
import gc
import json
import os
import subprocess
import time
import numpy as np
import onnx
import onnxruntime as ort

def read_telemetry():
    """Read CPU frequency, throttling status, and temperature on Raspberry Pi."""
    telemetry = {"freq_mhz": None, "throttled_hex": None, "temp_c": None}
    try:
        res = subprocess.run(['vcgencmd', 'measure_clock', 'arm'], capture_output=True, text=True, timeout=2)
        telemetry["freq_mhz"] = int(res.stdout.strip().split('=')[1]) / 1e6
    except Exception:
        try:
            with open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq') as f:
                telemetry["freq_mhz"] = int(f.read().strip()) / 1000
        except Exception:
            pass

    try:
        res = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=2)
        telemetry["throttled_hex"] = res.stdout.strip().split('=')[1]
    except Exception:
        pass

    try:
        res = subprocess.run(['vcgencmd', 'measure_temp'], capture_output=True, text=True, timeout=2)
        telemetry["temp_c"] = float(res.stdout.strip().replace("temp=", "").replace("'C", ""))
    except Exception:
        pass

    return telemetry

def lock_cpu_governor(gov="performance"):
    """Set CPU scaling governor across all cores."""
    try:
        for i in range(4):
            gov_path = f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor"
            if os.path.exists(gov_path):
                subprocess.run(f"echo {gov} | sudo tee {gov_path} > /dev/null", shell=True)
    except Exception as e:
        print(f"Warning: could not set CPU governor to {gov}: {e}")

def get_model_size_info(model_path):
    """Accurately count weight bytes from ONNX initializers."""
    file_bytes = os.path.getsize(model_path)
    m = onnx.load(model_path)
    weight_bytes = sum(len(init.raw_data) for init in m.graph.initializer if init.raw_data)
    return file_bytes / 1024.0, weight_bytes / 1024.0

def benchmark_single_session(model_path, X_test, threads=1, n_warmup=100, n_trials=1000):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name

    # Warmup
    for i in range(n_warmup):
        sample = X_test[i % len(X_test): (i % len(X_test)) + 1].astype(np.float32)
        sess.run(None, {input_name: sample})

    gc.collect()

    # Benchmark loop
    latencies = []
    for i in range(n_trials):
        sample = X_test[i % len(X_test): (i % len(X_test)) + 1].astype(np.float32)
        t0 = time.perf_counter()
        sess.run(None, {input_name: sample})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0) # convert to ms

    latencies = np.array(latencies)
    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies, ddof=1)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
    }

def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 ONNX Benchmark Suite")
    parser.add_argument("--data", default="X_test_sisfall.npy", help="Path to X_test_sisfall.npy")
    parser.add_argument("--warmup", type=int, default=100, help="Number of warmup iterations")
    parser.add_argument("--trials", type=int, default=1000, help="Number of timed benchmark iterations")
    parser.add_argument("--out", default="pi_benchmark_results.json", help="Output JSON path")
    args = parser.parse_args()

    lock_cpu_governor("performance")
    telem_start = read_telemetry()
    print("=" * 70)
    print(" Raspberry Pi 4 Model B Benchmark Suite")
    print(f" CPU Frequency: {telem_start['freq_mhz']} MHz | Throttled: {telem_start['throttled_hex']} | Temp: {telem_start['temp_c']}°C")
    print("=" * 70)

    if not os.path.exists(args.data):
        print(f"Error: Test data {args.data} not found. Please copy from Kaggle output.")
        return

    X_test = np.load(args.data)
    print(f"Loaded test data: {X_test.shape} ({X_test.nbytes / 1024:.1f} KB)")

    # Candidate models to evaluate
    MODELS = {
        # True Manual-GRU models (quantized GRU)
        "True INT8 Static (QOperator)": "fallnet_manual_int8_qop.onnx",
        "True INT8 Dynamic":            "fallnet_manual_int8dr.onnx",
        "True FP32":                    "fallnet_manual_fp32.onnx",
        # Legacy models (as submitted in v1)
        "Legacy INT8 Static (v1)":      "fallnet_int8.onnx",
        "Legacy INT8-DR (v1)":          "fallnet_int8dr.onnx",
        "Legacy FP32 (v1)":             "fallnet_preprocessed.onnx",
    }

    results = {"telemetry": telem_start, "benchmarks": {}}

    for name, path in MODELS.items():
        if not os.path.exists(path):
            print(f"Skipping {name} (file {path} not found)")
            continue

        file_kb, weight_kb = get_model_size_info(path)
        print(f"\nBenchmarking {name} ({file_kb:.1f} KB file, {weight_kb:.1f} KB weights)...")

        results["benchmarks"][name] = {
            "file_kb": file_kb,
            "weight_kb": weight_kb,
            "threads_1": benchmark_single_session(path, X_test, threads=1, n_warmup=args.warmup, n_trials=args.trials),
            "threads_4": benchmark_single_session(path, X_test, threads=4, n_warmup=args.warmup, n_trials=args.trials),
        }

        b1 = results["benchmarks"][name]["threads_1"]
        b4 = results["benchmarks"][name]["threads_4"]
        print(f"  1 thread:  mean = {b1['mean_ms']:.3f} ms (P95={b1['p95_ms']:.3f} ms, P99={b1['p99_ms']:.3f} ms)")
        print(f"  4 threads: mean = {b4['mean_ms']:.3f} ms (P95={b4['p95_ms']:.3f} ms, P99={b4['p99_ms']:.3f} ms)")

    telem_end = read_telemetry()
    results["telemetry_end"] = telem_end
    print(f"\nFinished. End Temp: {telem_end['temp_c']}°C | End Throttling: {telem_end['throttled_hex']}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved benchmark results to {args.out}")

if __name__ == "__main__":
    main()
