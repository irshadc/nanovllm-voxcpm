#!/usr/bin/env bash
# Deploy the nanovllm-voxcpm FastAPI service with VoxCPM2 on one Amazon EC2 G7 (g7.2xlarge) or
# G7e (g7e.2xlarge) instance, with the tuning described in aws-deployment/README.md.
#
# Run as root on the instance (sudo ./deploy.sh), or pass this file as EC2 user data.
# Safe to re-run: it reuses the existing venv, model and checkout, and restarts the service.
#
# Overrides (environment variables):
#   REPO_URL, REPO_REF  source to deploy (default: this fork, branch main)
#   MODEL_ID            Hugging Face model id (default openbmb/VoxCPM2)
#   HOST, PORT          service bind address (default 127.0.0.1:8000; use 0.0.0.0 to serve other hosts)
#   WARMUP_USERS        concurrent users for the warmup pass (default: 35 on G7, 65 on G7e)
#   WARMUP_S            warmup length in seconds (default 60)
set -euo pipefail

REPO_URL=${REPO_URL:-https://github.com/irshadc/nanovllm-voxcpm.git}
REPO_REF=${REPO_REF:-main}
MODEL_ID=${MODEL_ID:-openbmb/VoxCPM2}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
WARMUP_S=${WARMUP_S:-60}

INSTALL_DIR=/opt/voxcpm
REPO_DIR=$INSTALL_DIR/nanovllm-voxcpm
VENV=$INSTALL_DIR/venv
MODEL_DIR=$INSTALL_DIR/models/VoxCPM2
LOG_DIR=$INSTALL_DIR/logs
ENV_FILE=/etc/voxcpm.env
SERVICE=voxcpm
SERVICE_USER=voxcpm
READY_TIMEOUT_S=900  # engine start with the compiled diffusion transformer takes about 4 minutes

PYTHON_VERSION=3.14
TORCH_INDEX=https://download.pytorch.org/whl/cu132
TORCH_VERSION=2.15.0
TORCHAUDIO_VERSION=2.11.1  # latest torchaudio (no 2.15 release); the PyPI wheel needs torch>=2.11, decodes through torchcodec
TORCHCODEC_VERSION=0.17.0
FLASH_ATTN_VERSION=2.8.3
# No official flash-attn wheel exists for torch 2.15; this one is built by mjun0812/flash-attention-prebuild-wheels.
FLASH_ATTN_WHEEL=https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v1.5.0/flash_attn-${FLASH_ATTN_VERSION}+cu132torch2.15-cp314-cp314-linux_x86_64.whl

log() { echo "[voxcpm-deploy $(date -u +%H:%M:%S)] $*"; }

[ "$(id -u)" -eq 0 ] || { echo "run as root: sudo $0" >&2; exit 1; }
command -v nvidia-smi > /dev/null || { echo "nvidia-smi not found: use a GPU AMI with the NVIDIA driver" >&2; exit 1; }

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
case "$GPU_NAME" in
  *"RTX PRO 6000"*) DEFAULT_USERS=65 ;;  # G7e
  *"RTX PRO 4500"*) DEFAULT_USERS=35 ;;  # G7
  *) DEFAULT_USERS=16; log "GPU '$GPU_NAME' is not a G7 or G7e GPU; the tuning was measured on those" ;;
esac
WARMUP_USERS=${WARMUP_USERS:-$DEFAULT_USERS}
log "GPU: $GPU_NAME, warmup users: $WARMUP_USERS"

log "installing system packages"
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_TELEMETRY=1
apt-get -o DPkg::Lock::Timeout=900 update -q
apt-get -o DPkg::Lock::Timeout=900 install -y -q git ffmpeg curl
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

id "$SERVICE_USER" > /dev/null 2>&1 || useradd --system --create-home --home-dir "$INSTALL_DIR" "$SERVICE_USER"
mkdir -p "$INSTALL_DIR/models" "$LOG_DIR" "$INSTALL_DIR/cache"

log "fetching $REPO_URL ($REPO_REF)"
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" fetch --quiet origin "$REPO_REF"
  git -C "$REPO_DIR" checkout --quiet --detach FETCH_HEAD
else
  git clone --quiet --branch "$REPO_REF" "$REPO_URL" "$REPO_DIR"
fi

log "installing Python $PYTHON_VERSION, torch $TORCH_VERSION (CUDA 13.2), flash-attn $FLASH_ATTN_VERSION"
[ -x "$VENV/bin/python" ] || uv venv --quiet --python "$PYTHON_VERSION" "$VENV"
PY=$VENV/bin/python
CONSTRAINTS=$INSTALL_DIR/constraints.txt
cat > "$CONSTRAINTS" << EOF
torch==$TORCH_VERSION
torchaudio==$TORCHAUDIO_VERSION
torchcodec==$TORCHCODEC_VERSION
flash-attn==$FLASH_ATTN_VERSION
EOF
uv pip install --quiet --python "$PY" "torch==$TORCH_VERSION" "torchcodec==$TORCHCODEC_VERSION" --index-url "$TORCH_INDEX"
uv pip install --quiet --python "$PY" "$FLASH_ATTN_WHEEL" "torchaudio==$TORCHAUDIO_VERSION"
uv pip install --quiet --python "$PY" -c "$CONSTRAINTS" -e "$REPO_DIR" -e "$REPO_DIR/deployment"
"$PY" -c "import torch, flash_attn; assert torch.cuda.is_available(); print('torch', torch.__version__, 'flash_attn', flash_attn.__version__)"

if [ ! -f "$MODEL_DIR/config.json" ]; then
  log "downloading $MODEL_ID"
  "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL_ID', local_dir='$MODEL_DIR')"
fi
chown -R "$SERVICE_USER:$SERVICE_USER" "$INSTALL_DIR"

log "writing $ENV_FILE"
cat > "$ENV_FILE" << EOF
# Engine options added by this branch (both off upstream by default)
NANOVLLM_FINE_BUCKETS=1
NANOVLLM_COMPILE_DIT=1
# Server pool tuning (the deployment defaults are sized for a small GPU)
NANOVLLM_MODEL_PATH=$MODEL_DIR
NANOVLLM_SERVERPOOL_MAX_NUM_SEQS=512
NANOVLLM_SERVERPOOL_MAX_NUM_BATCHED_TOKENS=16384
NANOVLLM_SERVERPOOL_MAX_MODEL_LEN=4096
NANOVLLM_SERVERPOOL_GPU_MEMORY_UTILIZATION=0.9
NANOVLLM_SERVERPOOL_INFERENCE_TIMESTEPS=10
NANOVLLM_SERVERPOOL_DEVICES=0
# Caches on local disk
NANOVLLM_CACHE_DIR=$INSTALL_DIR/cache/nanovllm
TORCHINDUCTOR_CACHE_DIR=$INSTALL_DIR/cache/inductor
HF_HUB_DISABLE_TELEMETRY=1
EOF

cat > /etc/systemd/system/$SERVICE.service << EOF
[Unit]
Description=nanovllm-voxcpm TTS service (VoxCPM2)
After=network-online.target
Wants=network-online.target

[Service]
User=$SERVICE_USER
WorkingDirectory=$REPO_DIR
EnvironmentFile=$ENV_FILE
ExecStart=$VENV/bin/fastapi run deployment/app/main.py --host $HOST --port $PORT
Restart=on-failure
RestartSec=10
TimeoutStartSec=0
StandardOutput=append:$LOG_DIR/service.log
StandardError=append:$LOG_DIR/service.log

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --quiet "$SERVICE"
systemctl restart "$SERVICE"

log "waiting for the engine (up to ${READY_TIMEOUT_S}s; compiling the diffusion transformer takes a few minutes)"
deadline=$((SECONDS + READY_TIMEOUT_S))
until curl -sf "http://127.0.0.1:$PORT/ready" > /dev/null; do
  [ "$SECONDS" -lt "$deadline" ] || { echo "service not ready; see $LOG_DIR/service.log" >&2; exit 1; }
  systemctl is-active --quiet "$SERVICE" || { echo "service stopped; see $LOG_DIR/service.log" >&2; exit 1; }
  sleep 10
done

log "warming up: $WARMUP_USERS users for ${WARMUP_S}s, so first-use compilation does not hit real traffic"
"$PY" "$REPO_DIR/benchmark/bench_closed_loop_users.py" \
  --url "http://127.0.0.1:$PORT/generate" \
  --target-text-file "$REPO_DIR/benchmark/target_text_100w_en.txt" \
  --num-users "$WARMUP_USERS" --warmup-s 0 --duration-s "$WARMUP_S" \
  --json-out "$LOG_DIR/warmup.json" > "$LOG_DIR/warmup.log" 2>&1
log "warmup done ($LOG_DIR/warmup.log)"
log "ready: http://$HOST:$PORT  (docs at /docs, health at /health)"
