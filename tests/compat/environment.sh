# Reference installation. Callers may override the paths before sourcing.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export NCCL_HOME=${NCCL_HOME:-/usr/local/nccl}
export PATH=$HOME/.local/bin:$CUDA_HOME/bin:$PATH
export INFINILM_CXX11_ABI=${INFINILM_CXX11_ABI:-1}
export CXX=${CXX:-g++}
export PYTHON=${PYTHON:-python3}
