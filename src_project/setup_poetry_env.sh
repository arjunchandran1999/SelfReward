#!/bin/bash

# Exit on error
set -e

echo "Setting up optimal environment for self-rewarding-lm-pytorch using Poetry..."

# Check if poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "Poetry not found. Installing Poetry..."
    curl -sSL https://install.python-poetry.org | python3 -
    
    # Add Poetry to PATH for the current session
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create a new Poetry project
PROJECT_NAME="self-rewarding-lm"
PROJECT_DIR="./$PROJECT_NAME"

echo "Creating Poetry project: $PROJECT_NAME"
mkdir -p $PROJECT_DIR
cd $PROJECT_DIR

# Initialize Poetry project
poetry init --name $PROJECT_NAME --description "Self-rewarding language model implementation" --author "Your Name <your.email@example.com>" --python "^3.10" --no-interaction

# Add PyTorch with CUDA support
echo "Adding PyTorch with CUDA support..."
poetry add torch torchvision torchaudio --group main

# Add core dependencies
echo "Adding core dependencies..."
poetry add transformers==4.30.2 diffusers==0.18.2 accelerate==0.20.3

# Add additional dependencies
echo "Adding additional dependencies..."
poetry add datasets wandb tqdm einops bitsandbytes peft trl

# Add optional but recommended packages
echo "Adding optional packages for better performance..."
poetry add xformers

# Add the local package in development mode
echo "Adding self-rewarding-lm-pytorch in development mode..."
if [ -d "../../self-rewarding-lm-pytorch" ]; then
    poetry add --editable ../../self-rewarding-lm-pytorch
else
    echo "Warning: self-rewarding-lm-pytorch directory not found at ../../self-rewarding-lm-pytorch"
    echo "You may need to add it manually with: poetry add --editable /path/to/self-rewarding-lm-pytorch"
fi

# Create a verification script
cat > verify_installation.py << EOF
import sys
import torch
import transformers
import diffusers

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Transformers version: {transformers.__version__}")
print(f"Diffusers version: {diffusers.__version__}")

# Try to import the local package
try:
    import self_rewarding_lm_pytorch
    print("Successfully imported self_rewarding_lm_pytorch")
except ImportError as e:
    print(f"Error importing self_rewarding_lm_pytorch: {e}")
EOF

# Verify installation
echo "Verifying installation..."
poetry run python verify_installation.py

echo ""
echo "Environment setup complete!"
echo "To activate the environment, run: poetry shell"
echo ""
echo "Next steps:"
echo "1. Activate the environment: poetry shell"
echo "2. Run your script: poetry run python your_script.py"
echo ""
echo "Note: If you encounter any issues with CUDA, make sure your NVIDIA drivers are up to date." 