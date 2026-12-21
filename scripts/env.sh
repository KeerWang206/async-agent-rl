# Source from project root. Do not use user site packages or another project's verl.
export IF_PREFIX="${IF_PREFIX:-$HOME/miniconda3/envs/if}"
test -x "$IF_PREFIX/bin/python" || { echo "Missing if interpreter" >&2; return 1; }
export PATH="$IF_PREFIX/bin:$PATH" PYTHONPATH="$PWD/.vendor:$PWD"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/.cache/hf" VLLM_NO_USAGE_STATS=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor" TRITON_CACHE_DIR="$PWD/.cache/triton"
