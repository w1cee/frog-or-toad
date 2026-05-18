<div align="center">

# 🐸 FrogToad Classifier

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76b900?style=for-the-badge&logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)

**A deep learning classifier that tells frogs 🐸 from toads 🦎 using a single photo**

*Transfer Learning · EfficientNetV2 · GPU Accelerated · ~95% Accuracy*

---

</div>

## 📸 Demo

```
  🐸🦎 FrogToad Classifier
  ──────────────────────────────
  What do you want to check?
  1 — Frogs 🐸 (dataset\train\frog)
  2 — Toads 🦎 (dataset\train\toad)

  Choice (1/2): 2

  Class        Conf.    Progress               File
  ──────────────────────────────────────────────────────────────────────
  🦎 TOAD   96.8%  ███████████████████   1.jpg
  🐸 FROG   72.3%  ██████████████        2.jpg
  🦎 TOAD   88.1%  █████████████████     3.jpg

  ⚠️  Toads with confidence ≤ 50% (2 total):
  ──────────────────────────────────────────────────
    🦎? 31.2%  YOUR_PATH\dataset\train\toad\7.jpg
    🦎? 44.7%  YOUR_PATH\dataset\train\toad\23.jpg

  Open all in Explorer? (y/n): y
  Opened 2 files.
```

---

## 🧠 How It Works

The model uses **EfficientNetV2-S** pretrained on ImageNet, fine-tuned on ~1000 labeled photos of frogs and toads from [iNaturalist](https://www.inaturalist.org/).

Training uses a two-stage approach:
1. **Warmup** — only the classifier head is trained (5 epochs, fast)
2. **Full fine-tuning** — all layers unfrozen, AdamW + ReduceLROnPlateau

```
Photo (any size)
       ↓
  SquarePad → 224×224
       ↓
EfficientNetV2-S backbone
  (ImageNet weights)
       ↓
  Custom classifier head
       ↓
  frog 🐸  /  toad 🦎
```

---

## 📁 Project Structure

```
frogtoad-classifier/
├── 📂 dataset/
│   ├── train/
│   │   ├── frog/        ← training frog photos
│   │   └── toad/        ← training toad photos
│   └── val/
│       ├── frog/        ← validation frog photos
│       └── toad/        ← validation toad photos
├── 🐍 train.py          ← model training (GPU)
├── 🐍 predict.py        ← inference: single photo or entire folder
├── 🐍 split_dataset.py  ← split raw photos into train/val (80/20)
├── 🐍 rename.py         ← rename files to 1.jpg, 2.jpg...
├── 📄 requirements.txt
└── 📄 README.md
```

---

## ⚙️ Installation

### Requirements

| | |
|---|---|
| **OS** | Windows 10/11 or Linux |
| **Python** | **3.10 or 3.11** ⚠️ (3.12 not supported — DLL errors on Windows) |
| **GPU** | NVIDIA with CUDA support (optional but strongly recommended) |
| **VRAM** | 4 GB+ (tested on GTX 1080 8GB) |
| **RAM** | 8 GB+ |
| **Disk** | ~2 GB for model weights and cache |

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/frogtoad-classifier.git
cd frogtoad-classifier
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### Step 3 — Install dependencies

> ⚠️ **Important:** install NumPy first, then PyTorch — otherwise you'll get version conflicts

```bash
# 1. NumPy < 2 is required (newer versions break torch on Windows)
pip install "numpy<2"

# 2. PyTorch with CUDA 12.1 — for NVIDIA GTX/RTX
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. PyTorch CPU only (no GPU)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Rest of the dependencies
pip install -r requirements.txt
```

### Step 4 — Verify GPU is detected

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not found — will use CPU')"
```

Expected output:
```
PyTorch: 2.2.2+cu121
GPU: NVIDIA GeForce GTX 1080
```

---

## 🗂️ Dataset Preparation

Put your photos into folders:
```
dataset/
  frog/   ← all frog photos here
  toad/   ← all toad photos here
```

Then run the preparation scripts:

```bash
# Rename files to 1.jpg, 2.jpg, ...
python rename.py

# Split into train (80%) and val (20%)
python split_dataset.py
```

### Where to get the dataset

- [Reptiles and Amphibians — Kaggle](https://www.kaggle.com/datasets/vencerlanz09/reptiles-and-amphibians-image-dataset)
- [iNaturalist](https://www.inaturalist.org/) — expert-verified wildlife photos, no account needed

| Split | 🐸 Frogs | 🦎 Toads | Total |
|-------|---------|---------|-------|
| Train | 399     | 396     | 795   |
| Val   | 100     | 100     | 200   |

---

## 🚀 Training

```bash
python train.py
```

Console output:
```
Device: cuda
GPU: NVIDIA GeForce GTX 1080
VRAM: 8.0 GB

Classes: ['frog', 'toad']
Train: 795 | Val: 200

=== Stage 1: warmup head (5 epochs) ===
  Epoch 1/5 | train acc 0.731 | val acc 0.775
  Epoch 5/5 | train acc 0.819 | val acc 0.840

=== Stage 2: full fine-tuning (up to 45 epochs) ===
  Epoch 01/45 | train loss 0.4821 acc 0.851 | val loss 0.3421 acc 0.900 | lr 0.000300
  ✓ Saved! val acc 0.900
  ...
Done! Best accuracy: 95.0%
```

The best model is saved to `toad_model.pth` automatically.

**Estimated training time:**

| Hardware   | Time per epoch | ~30 epochs |
|------------|---------------|------------|
| GTX 1080   | ~20 sec       | ~10 min    |
| RTX 3080   | ~8 sec        | ~4 min     |
| CPU only   | ~15 min       | ~8 hours   |

---

## 🔍 Inference

### Interactive menu

```bash
python predict.py
```

### Single photo

```bash
python predict.py path\to\photo.jpg
```

### Entire folder

```bash
python predict.py path\to\folder\
```

---

## 📊 Results

| Metric             | Value   |
|--------------------|---------|
| Val Accuracy       | ~95%    |
| Val Loss           | ~0.18   |
| Model size         | ~85 MB  |
| Inference (GPU)    | ~15ms   |
| Inference (CPU)    | ~200ms  |

---

## 🔧 Troubleshooting

<details>
<summary><b>❌ OSError: [WinError 1114] DLL load failed</b></summary>

Python 3.12 is not supported. Use Python **3.10 or 3.11**.

```bash
python --version  # should be 3.10.x or 3.11.x
```
</details>

<details>
<summary><b>❌ No pretrained weights exist for efficientnetv2_s</b></summary>

Your timm version is outdated. Update it:

```bash
pip install --upgrade timm
```

Or change the model name in `train.py` and `predict.py`:
```python
model = timm.create_model("tf_efficientnetv2_s", ...)
```
</details>

<details>
<summary><b>❌ RuntimeError: An attempt has been made to start a new process</b></summary>

Windows multiprocessing issue. Set in `train.py`:
```python
num_workers=0
```
</details>

<details>
<summary><b>❌ NumPy 2.x warnings or crashes</b></summary>

```bash
pip install "numpy<2"
```
</details>

<details>
<summary><b>❌ GPU not detected / CUDA not available</b></summary>

Make sure you installed the CUDA version of PyTorch:

```bash
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Check your driver version:
```bash
nvidia-smi
```
</details>

<details>
<summary><b>❌ Disk C: runs out of space during training</b></summary>

Model weights download to C: by default. Redirect to another drive by adding to the top of `train.py`:

```python
import os
os.environ["TORCH_HOME"] = r"D:\torch_cache"
os.environ["HF_HOME"]    = r"D:\torch_cache"
```
</details>

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| [PyTorch](https://pytorch.org/) | 2.2.2 | Deep learning framework |
| [timm](https://github.com/huggingface/pytorch-image-models) | latest | EfficientNetV2 pretrained weights |
| [torchvision](https://pytorch.org/vision/) | 0.17.2 | Image transforms & datasets |
| [Pillow](https://python-pillow.org/) | latest | Image loading |
| [NumPy](https://numpy.org/) | <2.0 | Array ops (must be < 2) |

---

## 🗺️ Roadmap

- [x] Binary classification (frog vs toad)
- [x] GPU training with mixed precision
- [x] Two-stage fine-tuning
- [x] Interactive predict with menu
- [x] Auto-open uncertain photos in Explorer
- [ ] Telegram bot 🤖
- [ ] Species-level classification (37+ species)
- [ ] Web demo on Hugging Face Spaces
- [ ] Android / iOS app

---

## 📄 License

MIT — do whatever you want with it.

---

<div align="center">

Made with 🐸 and way too much coffee

</div>
