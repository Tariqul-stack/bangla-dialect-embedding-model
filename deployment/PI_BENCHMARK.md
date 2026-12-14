# Raspberry Pi 5 benchmark

Measures what it costs to compute one dialect embedding on a Raspberry Pi 5: latency, memory,
power, energy per embedding and temperature. It also checks that the deployed model gives the
same embeddings as on the training machine.

## 1. Prepare the models (on the Mac)

Export each model you want to compare. Every export writes `export/*.onnx` and
`export/reference.npz` (64 test sentences with their FP32 embeddings):

```bash
python -m src.export --run-dir runs/mamba1_ntxent/seed42        # best SSM (teacher)
python -m src.export --run-dir runs/mamba3_ntxent_spm/seed42     # smallest SSM (4.4M params)
python -m src.export --run-dir runs/banglabert_ntxent/seed42     # Transformer baseline
python -m src.export --run-dir runs/student_kd/seed42            # distilled student (after notebook 2)
```

Copy them into one folder with clear names, for example:

```
pi_models/
  mamba1_fp32.onnx   mamba1_int8.onnx   mamba1_reference.npz
  banglabert_fp32.onnx banglabert_int8.onnx banglabert_reference.npz
  ...
```

Each model has its own tokenizer, so a reference file only fits the models it came from.

Copy `pi_models/` and the `deployment/` folder to the Pi, by USB stick or by
`scp -r pi_models deployment pi@<pi-address>:~/edge/`.

## 2. Set up the Pi (once)

```bash
cd ~/edge
bash deployment/pi_setup.sh
```

It installs `onnxruntime`, `numpy` and `psutil` into `~/edge-venv`, then checks the temperature,
throttling and PMIC power sensors.

## 3. Run

Run each model family together with its own reference file:

```bash
~/edge-venv/bin/python deployment/pi_benchmark.py \
    --models pi_models/mamba1_fp32.onnx pi_models/mamba1_int8.onnx \
    --reference pi_models/mamba1_reference.npz \
    --threads 1 2 4 --duration 60 --label pi5 --out results/pi5_mamba1.json

~/edge-venv/bin/python deployment/pi_benchmark.py \
    --models pi_models/banglabert_fp32.onnx pi_models/banglabert_int8.onnx \
    --reference pi_models/banglabert_reference.npz \
    --threads 1 2 4 --duration 60 --label pi5 --out results/pi5_banglabert.json
```

- The script first measures **idle power for 30 s**: do not touch the board.
- It waits for the SoC to cool between runs, so every model starts at the same temperature.
- `cos` in the output should be at least 0.99. That shows the Pi computes the same embeddings
  as the training machine.

## 4. Power meter (ALIENTEK C0)

The PMIC measures the board's internal rails, not what the adapter delivers, so it reads lower
than a USB meter. Put the C0 between the adapter and the Pi. During each 60 s run, write down the
meter's average watts in a small table (model, threads, W). Report both numbers in the paper, and
say which one is the energy per embedding.

## 5. Conditions to report

Write these down for the paper: Raspberry Pi OS version (`cat /etc/os-release`), cooler
(Yahboom active cooler), power supply (27 W USB-C PD), room temperature, the CPU governor printed
by `pi_setup.sh`, and `throttled` from the results (it should be `0x0`).
