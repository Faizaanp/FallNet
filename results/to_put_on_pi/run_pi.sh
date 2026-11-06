#!/usr/bin/env bash
# run_pi.sh — Turnkey execution of FallNet Raspberry Pi 4 edge benchmark suite
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "================================================================================"
echo " FallNet Raspberry Pi 4 (Cortex-A72) Automated Edge Benchmark Runner"
echo "================================================================================"

# 1. Check or set performance CPU governor
if [ -d "/sys/devices/system/cpu/cpu0/cpufreq" ]; then
    CURRENT_GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor || echo "unknown")
    echo "[Power] Current CPU Governor: ${CURRENT_GOV}"
    if [ "${CURRENT_GOV}" != "performance" ]; then
        echo "[Power] Attempting to set performance governor (sudo)..."
        echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null 2>&1 || true
    fi
fi

# 2. Check telemetry
if command -v vcgencmd >/dev/null 2>&1; then
    CLOCK=$(vcgencmd measure_clock arm || echo "unknown")
    TEMP=$(vcgencmd measure_temp || echo "unknown")
    THROTTLED=$(vcgencmd get_throttled || echo "unknown")
    echo "[Telemetry] Clock: ${CLOCK} | Temp: ${TEMP} | Throttled: ${THROTTLED}"
fi

# 3. Virtual environment setup
VENV_DIR="${SCRIPT_DIR}/.venv_pi"
if [ ! -d "${VENV_DIR}" ]; then
    echo "[Setup] Creating Python virtual environment in ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip
    "${VENV_DIR}/bin/pip" install -r requirements_pi.txt
fi

source "${VENV_DIR}/bin/activate"

# 4. Run benchmark
echo "[Benchmark] Launching pi_benchmark.py (100 warmup, 1000 trials)..."
python3 pi_benchmark.py \
    --models_dir "${SCRIPT_DIR}" \
    --data "${SCRIPT_DIR}/X_test_sisfall.npy" \
    --labels "${SCRIPT_DIR}/y_test_sisfall.npy" \
    --trial_meta "${SCRIPT_DIR}/test_trial_meta.npz" \
    --raw_sample "${SCRIPT_DIR}/X_raw3_sample.npy" \
    --norm_stats "${SCRIPT_DIR}/norm_stats.npz" \
    --host_ref "${SCRIPT_DIR}/host_reference_logits.npz" \
    --warmup 100 \
    --trials 1000 \
    --out "${SCRIPT_DIR}/pi_benchmark_results.json"

echo "================================================================================"
echo " Benchmark completed successfully!"
echo " Results written to: ${SCRIPT_DIR}/pi_benchmark_results.json"
echo " Copy pi_benchmark_results.json back to paper1/results/ on your host PC."
echo "================================================================================"
