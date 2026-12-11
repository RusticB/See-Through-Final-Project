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
1. Clone the class project and see-through
# Clone the class project into your repository.
# Clone the upstream See-through repository separately into its own folder:
  mkdir CS450_Final_Project
  cd CS450_Final_Project

  git clone https://github.com/RusticB/See-Through-Final-Project.git See-Through-Final-Project
  git clone https://github.com/shitagaki-lab/see-through.git see-through

# The project should look something like this:
~/CS450_Final_Project/
├── see-through/
│   └── /  # Upstream See-through code
└── See-Through-Final-Project/
    └── /   # Class project and team work

After cloning both repositories, open a terminal in See-Through-Final-Project and apply the patch once:
  git -C ../see-through apply --check ../See-Through-Final-Project/patches/see-through-cpu-support.patch
  git -C ../see-through apply ../See-Through-Final-Project/patches/see-through-cpu-support.patch


2.0 Install Miniforge and create the environment:
    https://github.com/conda-forge/miniforge

2.1 On Windows, choose Just Me, use an installation location you can write to, and open Miniforge Prompt. Run this once 'conda init powershell', then close and reopen PowerShell(You may need to run it as Administrator first).
2.2 On macOS and Linux, install the appropriate Miniforge installer and open a new terminal:
  conda create -n see_through python=3.12 -y
  conda activate see_through

3. Install PyTorch:
**Important** CPU inference for Windows or Linux when you dont have a supported GPU:
  python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu

On macOS, install the standard PyTorch packages:
  python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0

NVIDIA GPU — for compatible NVIDIA GPU and CUDA setup, the upstream repository documents this PyTorch build:
  python -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128

4. Install the see-through environment:
  https://github.com/shitagaki-lab/see-through#environment-setup

  cd ../see-through
  python -m pip install -r requirements.txt
  For Windows: New-Item -ItemType Junction -Path .\assets -Target "$PWD\common\assets"
  For macOS or Linux: ln -s common/assets assets

5. Install and run the class web application:
  cd ../See-Through-Final-Project
  conda activate see_through
  python -m pip install -r requirements-app.txt

  Set the see-through path and python interpreter with the sibling-folder layout:
  SEE_THROUGH_DIR=../see-through
  SEE_THROUGH_PYTHON=python

  Run the app from the projects root folder:
  python -m streamlit run app.py

Open the class project folder in VS Code. Press Ctrl+Shift+P, choose Python: Select Interpreter, then select see_through (Python 3.12).

Install python -m pip install python-dotenv
Run python -m streamlit run app.py to open the streamlit application.
```
