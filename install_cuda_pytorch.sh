#!/bin/bash
# Script to install CUDA-enabled PyTorch after creating the conda environment
# Usage: ./install_cuda_pytorch.sh [cu118|cu121]

set -e

CUDA_VERSION=${1:-cu121}

if [ "$CUDA_VERSION" != "cu118" ] && [ "$CUDA_VERSION" != "cu121" ]; then
  echo "Error: CUDA version must be 'cu118' or 'cu121'"
  echo "Usage: $0 [cu118|cu121]"
  exit 1
fi

echo "Installing PyTorch 2.3.0 with CUDA $CUDA_VERSION support..."
echo "Note: cu121 (CUDA 12.1) is recommended for systems with CUDA 12.2+ runtime"
pip install torch==2.3.0 torchvision==0.18.0 --extra-index-url https://download.pytorch.org/whl/$CUDA_VERSION

echo ""
echo "PyTorch with CUDA installed successfully!"
echo "Verify CUDA availability with:"
echo "  python -c 'import torch; print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}\")'"

