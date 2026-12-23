set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export W="$PWD" ROOT="$(dirname "$PWD")"
test -d "$ROOT/env"
export HOME="$ROOT/home" TMPDIR="$ROOT/tmp" TEMP="$ROOT/tmp" TMP="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" XDG_CONFIG_HOME="$ROOT/home/config" XDG_RUNTIME_DIR="$ROOT/tmp"
export HF_HOME="$ROOT/cache/hf" TORCH_HOME="$ROOT/cache/torch" TRITON_CACHE_DIR="$ROOT/cache/triton" CUDA_CACHE_PATH="$ROOT/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" TORCH_EXTENSIONS_DIR="$ROOT/cache/extensions"
export PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/webdeps" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
export PATH="$ROOT/env/bin:/usr/local/cuda-11.8/bin:/usr/bin:/bin" PY="$ROOT/env/bin/python3.10" CUDA_HOME=/usr/local/cuda-11.8
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false T2P_MODEL_PARALLEL=0 T2P_TRAIN_MODEL_PARALLEL=0 HF_HUB_OFFLINE=1
export T2P_REPLAY_IMAGE_ROOT="$W/input" NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export ML1M_DATASET_DIR="$ROOT/WebSim_Dataset/MM-ML-1M-main" PORT=19014
test "$(nvidia-smi -i 5,6 --query-gpu=uuid --format=csv,noheader)" = "$(cat gpus.txt)"
test "$(sort -u gpus.txt | wc -l)" -eq 2
