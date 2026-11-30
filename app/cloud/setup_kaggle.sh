#!/usr/bin/env bash
# Automated, idempotent Phase 3 setup for Kaggle Notebooks (2x Tesla T4, SM 7.5).
# - Creates an isolated Python 3.10.16 mamba environment (avoiding Kaggle's Python 3.13 base)
# - Installs PyTorch 2.5.1+cu121, TensorRT 8.6.1, Polygraphy, cuda-python, and server deps
# - Downloads ONLY ditto_cfg + ditto_onnx from HuggingFace (skipping Ampere+ & PyTorch weights)
#   or mounts pre-built T4 engines from /kaggle/input/ditto-trt-t4 if attached.
# - Installs cloudflared binary for WSS tunneling in Phase 5+.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_PREFIX="${DITTO_ENV_PREFIX:-/opt/ditto_env}"
TRT_INPUT_DIR="${DITTO_TRT_INPUT_DIR:-/kaggle/input/ditto-trt-t4}"
TRT_OUT_DIR="${REPO_ROOT}/checkpoints/ditto_trt_t4"
OPT_LEVEL="${DITTO_TRT_OPT_LEVEL:-3}"
if [ -f "${REPO_ROOT}/app/cloud/env_vars.sh" ]; then
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/app/cloud/env_vars.sh" || true
fi

echo "=== [1/6] Checking disk space ==="
df -h "${REPO_ROOT}" /opt /tmp || true

echo "=== [2/6] Installing system helpers (cloudflared if missing) ==="
if ! command -v cloudflared >/dev/null 2>&1; then
    echo "Installing cloudflared into /usr/local/bin/cloudflared..."
    mkdir -p /tmp/bin
    curl -fsSL -o /tmp/bin/cloudflared \
        https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    chmod +x /tmp/bin/cloudflared
    mv /tmp/bin/cloudflared /usr/local/bin/cloudflared 2>/dev/null || true
    export PATH="/tmp/bin:${PATH}"
fi
command -v cloudflared || true

echo "=== [3/6] Creating isolated Python 3.10.16 environment at ${ENV_PREFIX} via uv ==="
if [ ! -x "${ENV_PREFIX}/bin/python" ]; then
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
    fi
    uv python install 3.10.16
    uv venv --python 3.10.16 --seed "${ENV_PREFIX}"
fi
PY="${ENV_PREFIX}/bin/python"
PIP="${ENV_PREFIX}/bin/pip"

echo "=== [4/6] Installing PyTorch 2.5.1+cu121, TensorRT 8.6.1 & Server Dependencies ==="
if ! "${PY}" -c "import torch, tensorrt as trt; assert trt.__version__.startswith('8.6')" >/dev/null 2>&1; then
    "${PIP}" install --upgrade pip "setuptools==75.1.0" "wheel==0.44.0"
    "${PIP}" install \
        torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121
    "${PIP}" install --no-build-isolation --extra-index-url https://pypi.nvidia.com \
        tensorrt-libs==8.6.1 tensorrt-bindings==8.6.1 tensorrt==8.6.1
    "${PIP}" install --extra-index-url https://pypi.nvidia.com \
        -r "${REPO_ROOT}/app/requirements-server.txt"
else
    echo "PyTorch + TensorRT 8.6.x already present in ${ENV_PREFIX}; ensuring server deps..."
    "${PIP}" install -q -r "${REPO_ROOT}/app/requirements-server.txt"
fi

CUDNN8_DIR="/opt/cudnn8"
if [ ! -f "${CUDNN8_DIR}/nvidia/cudnn/lib/libcudnn.so.8" ]; then
    echo "Installing separate cuDNN 8 (8.9.7.29) for TensorRT 8.6.1 into ${CUDNN8_DIR}..."
    "${PIP}" install --no-deps --target "${CUDNN8_DIR}" nvidia-cudnn-cu12==8.9.7.29
fi

# Persist LD_LIBRARY_PATH helper so libnvinfer.so.8, libcudnn.so.8 and CUDA libs resolve
ENV_VARS_SH="${REPO_ROOT}/app/cloud/env_vars.sh"
TRT_LIBS_DIR="$("${PY}" -c "import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))")"
NVIDIA_LIBS="$("${PY}" -c "import os, site, glob; dirs=[]; [dirs.extend(glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))) for sp in site.getsitepackages()]; print(':'.join(dirs))")"
CUDNN8_LIB="${CUDNN8_DIR}/nvidia/cudnn/lib"

cat > "${ENV_VARS_SH}" <<EOF
export PATH="${HOME}/.local/bin:/tmp/bin:${ENV_PREFIX}/bin:\${PATH}"
export LD_LIBRARY_PATH="${TRT_LIBS_DIR}:${CUDNN8_LIB}:${NVIDIA_LIBS}:\${LD_LIBRARY_PATH:-}"
export DITTO_PYTHON="${PY}"
export CUDA_VISIBLE_DEVICES="\${CUDA_VISIBLE_DEVICES:-0,1}"
EOF
# shellcheck source=/dev/null
source "${ENV_VARS_SH}"

echo "=== [5/6] Preparing Ditto checkpoints (minimal disk footprint) ==="
mkdir -p "${REPO_ROOT}/checkpoints"

if [ ! -d "${TRT_INPUT_DIR}" ]; then
    FOUND_TRT_DIR=$(find /kaggle/input -maxdepth 5 -type d -name "ditto-trt-t4" 2>/dev/null | head -n 1 || true)
    if [ -n "${FOUND_TRT_DIR}" ]; then
        TRT_INPUT_DIR="${FOUND_TRT_DIR}"
    fi
fi

if [ -d "${TRT_INPUT_DIR}" ] && [ "$(ls -A "${TRT_INPUT_DIR}"/*.engine 2>/dev/null | wc -l)" -ge 12 ]; then
    echo "Found prebuilt T4 TensorRT engines at ${TRT_INPUT_DIR}! Linking without conversion."
    rm -rf "${TRT_OUT_DIR}"
    ln -s "${TRT_INPUT_DIR}" "${TRT_OUT_DIR}"
fi

# Download ditto_cfg (and ditto_onnx only if T4 engines aren't already prebuilt)
if [ ! -d "${REPO_ROOT}/checkpoints/ditto_cfg" ] || [ ! -d "${TRT_OUT_DIR}" ]; then
    REPO_ROOT="${REPO_ROOT}" TRT_OUT_DIR="${TRT_OUT_DIR}" "${PY}" - <<'PYEOF'
from huggingface_hub import snapshot_download
import os

repo_root = os.environ["REPO_ROOT"]
trt_out = os.environ["TRT_OUT_DIR"]
patterns = ["ditto_cfg/*"]
if not os.path.exists(trt_out):
    patterns.append("ditto_onnx/*")

print("Downloading from digital-avatar/ditto-talkinghead:", patterns)
snapshot_download(
    repo_id="digital-avatar/ditto-talkinghead",
    local_dir=os.path.join(repo_root, "checkpoints"),
    allow_patterns=patterns,
)
PYEOF
fi

echo "=== [6/6] Verifying environment & building missing T4 TensorRT engines (opt_level=${OPT_LEVEL}) ==="
"${PY}" "${REPO_ROOT}/app/cloud/verify_env.py"

if [ ! -L "${TRT_OUT_DIR}" ]; then
    "${PY}" "${REPO_ROOT}/app/cloud/convert_trt_kaggle.py" \
        --onnx_dir "${REPO_ROOT}/checkpoints/ditto_onnx" \
        --trt_dir "${TRT_OUT_DIR}" \
        --opt_level "${OPT_LEVEL}"
fi

echo "=== Running Phase 3 Ditto T4 verification ==="
"${PY}" "${REPO_ROOT}/app/cloud/verify_trt_kaggle.py" \
    --data_root "${TRT_OUT_DIR}" \
    --cfg_pkl "${REPO_ROOT}/checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl"

echo "=== Setup & Phase 3 verification complete! ==="
echo "Next time, source ${ENV_VARS_SH} or use ${PY}."
