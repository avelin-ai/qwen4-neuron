#!/bin/bash
# Set up an inf2 / trn1 machine started from the Neuron Deep Learning AMI (Ubuntu 24.04, Neuron SDK 2.34,
# torch-neuronx 2.14.3.1). Idempotent. Run from the repository root:  bash scripts/setup_dlami.sh [weights_dir]
#   1. versions of the environment                                  -> logs/env.txt
#   2. python deps inside the AMI's torch-neuronx venv; transformers at a pinned commit with --no-deps, so the AMI's
#      torch / torch-neuronx are never replaced (transformers is used for the config class, tokenizer and tests)
#   3. weights of Qwen/Qwen4-35B-A3B at a pinned revision (public, no token; ~114 GB) on local NVMe if the machine has
#      it, then SHA-256 of every LFS file                             -> logs/sha_check.log
set -uo pipefail
cd "$(dirname "$0")/.."; R=$(pwd); mkdir -p logs
REV=c93e56b88723044caa5fb44d752795e41f7a0cc8          # Qwen/Qwen4-35B-A3B revision the port was tested on
TX=7244d1e8328506e650b7d40a28312dcf29d77594           # transformers commit with qwen4_moe (5.28.0.dev0)

VENV=$(ls -d /opt/aws_neuronx_venv_torch_neuronx* /opt/aws_neuronx_venv_pytorch* 2>/dev/null | grep -v -i inference | head -1)
[ -n "$VENV" ] || { echo "no torch-neuronx venv under /opt: is this the Neuron DLAMI?"; exit 1; }
echo "$VENV" > logs/venv_path
export PATH=$VENV/bin:$PATH                            # neuronx-cc must be on PATH for the compile workers
{
  date -u; uname -a; nproc; free -g
  neuron-ls 2>&1 | head -40
  python -c "import torch, torch_neuronx; print('torch', torch.__version__, 'torch_neuronx', torch_neuronx.__version__)"
  pip freeze 2>/dev/null | grep -i -E "neuron|torch|numpy"
} > logs/env.txt 2>&1

fail() { echo "setup failed: $1 (see logs/)"; exit 1; }
pip install -q "safetensors==0.8.0" "tokenizers==0.23.3" "jinja2==3.1.6" "huggingface_hub>=1.0" regex pyyaml tqdm \
  > logs/pip.log 2>&1 || fail "pip install"
pip install -q --no-deps "git+https://github.com/huggingface/transformers@$TX" >> logs/pip.log 2>&1 \
  || fail "transformers install"
python -c "import transformers; print('transformers', transformers.__version__)" >> logs/env.txt 2>&1 \
  || fail "transformers import"
# images: pillow; video: torchvision, the CPU build matching the venv's torch (+cpu)
pip install -q pillow >> logs/pip.log 2>&1 || fail "pillow install"
python -c "import torchvision" 2>/dev/null || pip install -q --no-deps --force-reinstall "torchvision==0.29.*" \
  --index-url https://download.pytorch.org/whl/cpu >> logs/pip.log 2>&1 || fail "torchvision install"  # CPU build
python -c "import PIL, torchvision; print('pillow', PIL.__version__, 'torchvision', torchvision.__version__)" \
  >> logs/env.txt 2>&1 || fail "pillow / torchvision import"

D=${1:-$R/weights}
if [ "$D" = "$R/weights" ] && mountpoint -q /opt/dlami/nvme; then
  sudo mkdir -p /opt/dlami/nvme/weights && sudo chown "$USER" /opt/dlami/nvme/weights
  [ -e "$D" ] || ln -s /opt/dlami/nvme/weights "$D"
fi
mkdir -p "$D"
if [ ! -f logs/download.done ]; then
  t0=$(date +%s)
  hf download Qwen/Qwen4-35B-A3B --revision $REV --local-dir "$D/Qwen4-35B-A3B" > logs/download.log 2>&1 \
    && echo "$(( $(date +%s) - t0 )) s" > logs/download.done || fail "weights download"
fi
(cd "$D" && sha256sum -c "$R/scripts/qwen4_lfs_sha256.txt" > "$R/logs/sha_check.log" 2>&1)
rc=$?
echo "weights: $D/Qwen4-35B-A3B; files OK: $(grep -c ': OK' logs/sha_check.log) of $(grep -c . scripts/qwen4_lfs_sha256.txt)"
[ $rc -eq 0 ] || fail "SHA-256 check"
