#!/bin/bash

# Exit on error
set -e

echo "Setting up optimal environment for self-rewarding-lm-pytorch..."

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Conda not found. Please install Miniconda or Anaconda first."
    echo "Visit: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Create conda environment
ENV_NAME="self-rewarding-lm"
PYTHON_VERSION="3.10"

echo "Creating conda environment: $ENV_NAME with Python $PYTHON_VERSION"
conda create -y -n $ENV_NAME python=$PYTHON_VERSION

# Activate the environment
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

# Install PyTorch with CUDA support
echo "Installing PyTorch with CUDA support..."
conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install core dependencies
echo "Installing core dependencies..."
pip install transformers==4.30.2 diffusers==0.18.2 accelerate==0.20.3

# Install additional dependencies
echo "Installing additional dependencies..."
pip install datasets wandb tqdm einops bitsandbytes peft trl

# Install optional but recommended packages
echo "Installing optional packages for better performance..."
pip install xformers

# Install the local package in development mode
echo "Installing self-rewarding-lm-pytorch in development mode..."
if [ -d "../self-rewarding-lm-pytorch" ]; then
    pip install -e ../self-rewarding-lm-pytorch
else
    echo "Warning: self-rewarding-lm-pytorch directory not found at ../self-rewarding-lm-pytorch"
    echo "You may need to install it manually with: pip install -e /path/to/self-rewarding-lm-pytorch"
fi

# Verify installation
echo "Verifying installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
python -c "import diffusers; print(f'Diffusers version: {diffusers.__version__}')"

echo ""
echo "Environment setup complete!"
echo "To activate the environment, run: conda activate $ENV_NAME"
echo ""
echo "Next steps:"
echo "1. Activate the environment: conda activate $ENV_NAME"
echo "2. Run your script: python your_script.py"
echo ""
echo "Note: If you encounter any issues with CUDA, make sure your NVIDIA drivers are up to date." 