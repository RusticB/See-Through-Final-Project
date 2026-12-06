# See-Through Final Project

A local application for our computer graphics final project. It accepts one anime character illustration, calls the pretrained [See-through pipeline](https://github.com/shitagaki-lab/see-through), and provides the resulting layered PSD and intermediate previews.

## Project description

> We build a lightweight application around See-through’s pretrained pipeline to decompose a single anime character illustration into semantic layers, estimate pseudo-depth, and export a layered PSD. We evaluate the output and usability on several input illustrations.

The output can be used as a starting point for 2.5D animation workflows. This project does not build a rig or generate an animation.

## What is in scope

- Upload one PNG, JPEG, or WEBP illustration.
- Run the published pretrained pipeline for transparent-layer generation, semantic part decomposition, and pseudo-depth estimation.
- Show status, errors, the input, and available intermediate image previews.
- Download the layered PSD.
- Evaluate results on a small set of properly licensed test illustrations and document limitations.

We do not train models, recreate the model architecture, build a rig, or render an animation.

## Architecture

This repository contains our original Streamlit interface and a thin process adapter. The See-through source repository and its model weights are installed separately and are not copied into this repository. The adapter invokes the upstream `inference/scripts/inference_psd.py` command and displays the outputs it produces.

## Requirements and compute

- Git and Conda (or a compatible Python environment manager).
- Python 3.12, following the upstream setup instructions.
- A CUDA-capable NVIDIA GPU is recommended. The upstream default at 1280 resolution uses approximately 12–16 GB VRAM.
- The first model run downloads model weights and may take longer than later runs. Keep enough disk space for the environment, model cache, and generated outputs.

See-through's dependencies are substantial and include compiled packages. Follow the current upstream README for the correct PyTorch/CUDA command for your machine. Installing only this repository's `requirements-app.txt` does not install the models.

## Setup

```bash
1. Clone the class project and See-through
# Clone the class project into your repository.
# Clone the upstream See-through repository separately into its own folder:
  mkdir ~/CS450_Final_Project/
  git clone git@github.com:your_username/See-Through-Final-Project.git
  git clone https://github.com/shitagaki-lab/see-through.git


# The project should look something like this:
~/CS450_Final_Project/
├── see-through/
│   └── /  # Upstream See-through code
└── See-Through-Final-Project/
    └── /   # Class project and team work

2. Install miniforge and run as Administrator:
     https://github.com/conda-forge/miniforge

# Use "Just Me" and set the destination to: "C:\miniforge3"
# Install and reopen Miniforge Prompt from Start
# In Miniforge Prompt, run: conda init powershell

3. Install the See-through environment:
https://github.com/shitagaki-lab/see-through#environment-setup

# 1. Create environment
conda create -n see_through python=3.12 -y
conda activate see_through

# 2. Install PyTorch
aarch64 users: the pinned versions below may not be available; use torch>=2.9.0 instead
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
  --index-url https://download.pytorch.org/whl/cpu

# 3. AMD ROCm users: install the ROCm wheel set that matches your local ROCm runtime instead.
For example, on ROCm 7.2: pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.2

# 4. Install dependencies (includes common utilities and annotators)
python -m pip install -r requirements.txt

# 5. Create assets symlink (you can also copy assets to the root if you prefer)
New-Item -ItemType Junction -Path .\assets -Target "$PWD\common\assets"

Select the Conda environment for VS Code: press Ctrl+Shift+P, choose Python:
Select Interpreter, then select see_through (Python 3.12).
```
