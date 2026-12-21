# First visible GPU hosts vLLM. The second hosts the actor and reference.
export CUDA_VISIBLE_DEVICES=${DEVICE:-0,1}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$PWD/.cache/vllm" VLLM_HOST_IP=127.0.0.1
export NO_PROXY="127.0.0.1,localhost,$(hostname),${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
mkdir -p runs
