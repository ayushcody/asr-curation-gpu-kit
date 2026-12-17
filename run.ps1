# Windows (PowerShell). Usage: .\run.ps1 [-Pack audio_pack]
param([string]$Pack = "audio_pack")
$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# faster-whisper on Windows needs cuBLAS + cuDNN DLLs on PATH
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
$libs = python -c "import os,nvidia.cublas,nvidia.cudnn;print(os.path.join(list(nvidia.cublas.__path__)[0],'bin')+';'+os.path.join(list(nvidia.cudnn.__path__)[0],'bin'))"
$env:PATH = "$libs;$env:PATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('GPU:', torch.cuda.get_device_name(0))"
python run.py --pack $Pack --out results --limit 20
if ($LASTEXITCODE -ne 0) { exit 1 }
Remove-Item -Recurse -Force results
python run.py --pack $Pack --out results
