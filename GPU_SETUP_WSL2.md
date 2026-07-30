# GPU Setup: TensorFlow + RTX 3070 via WSL2

## Architecture

```
Windows → NVIDIA Driver (Windows) → WSL2 (Ubuntu) → CUDA Toolkit → TensorFlow
```

The GPU driver is installed **on Windows only**. Inside WSL2 - only the CUDA toolkit (no driver needed).

## Step 1 - Update NVIDIA Driver on Windows

Download the latest Game Ready or Studio Driver for RTX 3070:
https://www.nvidia.com/Download/index.aspx

Requirement: driver ≥ 525.x for CUDA 12.x.

Verify in PowerShell:
```powershell
nvidia-smi
```
Should show RTX 3070 and driver version.

## Step 2 - Enable WSL2

In PowerShell (as Administrator):
```powershell
wsl --install -d Ubuntu-22.04
wsl --set-default-version 2
```

Restart Windows after installation.

Verify WSL version:
```powershell
wsl -l -v
```
Should show `VERSION 2`.

## Step 3 - Verify GPU is visible inside WSL2

Open Ubuntu (WSL2) and run:
```bash
nvidia-smi
```
If RTX 3070 is listed - you're good. If not - reinstall the Windows driver.

> WSL2 passes the GPU through automatically via the Windows driver. No second driver inside WSL2 is needed.

## Step 4 - Install CUDA Toolkit inside WSL2

```bash
# Add NVIDIA CUDA repository for Ubuntu 22.04
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-3
```

Add to `~/.bashrc`:
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```
Apply:
```bash
source ~/.bashrc
```

Verify:
```bash
nvcc --version
# Expected: Cuda compilation tools, release 12.3
```

## Step 5 - Create venv and install TensorFlow

```bash
cd /mnt/n/-LEARNING/--Portfolio/computer-vision-cifar10-classification

# Create venv locally (not on NAS - slow I/O)
python3 -m venv ~/venvs/cv-cifar10-wsl

# Activate
source ~/venvs/cv-cifar10-wsl/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> TensorFlow 2.17 automatically detects and uses the GPU - no separate `tensorflow-gpu` package needed.

## Step 6 - Verify TensorFlow sees the GPU

```bash
python3 -c "
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print('GPUs:', gpus)
print('TF version:', tf.__version__)
"
```

Expected output:
```
GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
TF version: 2.17.x
```

## Step 7 - Open the project in Jupyter

Drive `N:` is accessible in WSL2 as `/mnt/n/`:
```bash
source ~/venvs/cv-cifar10-wsl/bin/activate
cd /mnt/n/-LEARNING/--Portfolio/computer-vision-cifar10-classification
jupyter lab
```

Browser opens at `localhost:8888`.

## Common Issues

| Problem | Cause | Fix |
|---|---|---|
| `nvidia-smi` fails in WSL2 | Outdated Windows driver | Update to ≥ 525.x |
| `No GPU found` in TF | CUDA not in PATH | Add export lines to `~/.bashrc` |
| Slow file access | NAS latency | Always launch Jupyter from `/mnt/n/...` directly |
| `OOM` (out of memory) | Batch size too large | Reduce `BATCH_SIZE` to 64 or 32 |

## Expected Training Speed

| | CPU (64 GB RAM) | RTX 3070 (WSL2) |
|---|---|---|
| Phase 1, 10K, 10 epochs | ~8–12 min | ~1–2 min |
| Phase 2, 10K, 10 epochs | ~15–20 min | ~2–4 min |
| Phase 1, 50K, 10 epochs | ~40–60 min | ~8–12 min |
