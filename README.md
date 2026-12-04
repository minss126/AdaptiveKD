# Paper reproduction

Tables 1, 2, 3, 5, 6, and 7 and Figure 1. Use Linux and Python 3.10. Retraining
requires a CUDA-capable NVIDIA GPU.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Report from saved traces

```sh
python reproduce.py report all --reference --output results/reference
```

Writes CSV and Markdown tables and the Figure 1 PDFs without training or datasets.

## Retrain

Extract the CIFAR Python archives under `data/`. For TinyImageNet and
ImageNet100-64, use the following commands or provide existing class-organized
`train/` and `val/` folders via `--tiny-data` and `--imagenet-data`.

```sh
python prepare_data.py tinyimagenet /path/to/extracted/tiny-imagenet-200 data/tiny-imagenet-200
python prepare_data.py imagenet100_64 /path/to/class-organized/ILSVRC2012 data/imagenet100_resized_64_png
```

Images are not included. If the ImageNet preparation command cannot match the
reference fingerprint, use a verified copy of the benchmark's 64×64 PNG data.

```sh
python reproduce.py check table1 --check-data
python reproduce.py run table1 --gpus 0,1
python reproduce.py report table1 --output results/retrained
```

Replace `table1` with another table, `figure1`, or `all`. Table 2 reuses Table 5
runs. Use `list --help` for filters and `run --help` for multi-machine sharding.
The full matrix is 739 runs (~1,683 GPU-hours in the original logs).
GPU and software differences can affect the final digits.

Table 3 includes `JS → normalized L2`. To retrain and report only that row:

```sh
python reproduce.py run table3 --method adaptive_l2 --gpus 0,1
python reproduce.py report table3 --method adaptive_l2
```

## Metrics

Accuracy averages the final classifier's last 30 rounds. Tables 3 and 5 use
seeds 0–2; Table 5 uses population standard deviation. Table 2 averages the gains
computed from two-decimal means. Table 1's λ=0 uses the sweep's model path rather
than Table 5's Plain path. Table 7 uses FedACL's local objective under FedAvg.
