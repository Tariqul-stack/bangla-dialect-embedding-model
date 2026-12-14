#!/usr/bin/env bash
# One-time setup + sanity check on a Raspberry Pi 5 (Raspberry Pi OS 64-bit, Bookworm or newer).
#
#   bash deployment/pi_setup.sh          # creates ~/edge-venv and checks the sensors
#
set -euo pipefail

VENV="${VENV:-$HOME/edge-venv}"

echo "== Board"
tr -d '\0' < /proc/device-tree/model 2>/dev/null && echo || echo "(not a Raspberry Pi?)"
uname -m
free -h | head -2

echo "== Python environment ($VENV)"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q numpy onnxruntime psutil
"$VENV/bin/python" -c "import onnxruntime, numpy, psutil; print('onnxruntime', onnxruntime.__version__)"

echo "== Sensors"
if command -v vcgencmd >/dev/null; then
  vcgencmd measure_temp
  vcgencmd get_throttled            # 0x0 = never throttled / under-voltage since boot
  vcgencmd measure_clock arm
  if vcgencmd pmic_read_adc >/dev/null 2>&1; then
    vcgencmd pmic_read_adc | grep -E "VDD_CORE|EXT5V" || true
    echo "PMIC power readings: OK"
  else
    echo "pmic_read_adc not available (needs a Pi 5 with recent firmware: sudo apt full-upgrade)"
  fi
else
  echo "vcgencmd not found: power/temperature will not be recorded"
fi
echo "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"

echo
echo "Ready. Run the benchmark with:"
echo "  $VENV/bin/python deployment/pi_benchmark.py --models models/*.onnx --reference models/reference.npz --out results/pi5.json"
