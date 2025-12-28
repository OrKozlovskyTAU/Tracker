#!/bin/bash
# Setup script for creating conda environment for TAPNext inference

set -e

echo "Creating conda environment 'tapnet' from environment.yml..."
conda env create -f environment.yml

echo ""
echo "Environment created successfully!"
echo ""
echo "To activate the environment, run:"
echo "  conda activate tapnet"
echo ""
echo "CUDA Support (optional but recommended for GPU acceleration):"
echo "  If you have CUDA installed and want GPU support, reinstall PyTorch with CUDA:"
echo "    pip install torch==2.3.0 torchvision==0.18.0 --extra-index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8"
echo "    OR"
echo "    pip install torch==2.3.0 torchvision==0.18.0 --extra-index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1"
echo ""
echo "After activating, make sure to set PYTHONPATH:"
echo "  export PYTHONPATH=\$(cd .. && pwd):\$(pwd):\$PYTHONPATH"
echo ""
echo "Note: The tapnet package is NOT installed via conda."
echo "Make sure the tapnet package is available in your PYTHONPATH."
echo ""
echo "Then you can run the inference script:"
echo "  python tapnet/tapnext_inference.py --input_dir <your_image_dir> --output_path output.mp4"

