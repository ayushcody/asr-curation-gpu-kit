#!/usr/bin/env bash
# Linux / WSL2. Usage: ./run.sh [path/to/audio_pack]
set -euo pipefail
PACK="${1:-audio_pack}"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# faster-whisper needs cuBLAS + cuDNN 9 for CUDA 12 on Linux
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
export LD_LIBRARY_PATH="$(python -c 'import os,nvidia.cublas.lib,nvidia.cudnn.lib;print(os.path.dirname(nvidia.cublas.lib.__file__)+":"+os.path.dirname(nvidia.cudnn.lib.__file__))'):${LD_LIBRARY_PATH:-}"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('GPU:', torch.cuda.get_device_name(0))"
python run.py --pack "$PACK" --out results --limit 20 && rm -rf results   # smoke test on 20 segments
python run.py --pack "$PACK" --out results
