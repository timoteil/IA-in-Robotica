#!/usr/bin/env bash
set -euo pipefail

# Start the GraspGenX ZMQ inference server on the H200 host.
# Binds to 127.0.0.1 by default so laptop traffic travels securely over SSH tunnel:
#   ssh -N -L 5556:127.0.0.1:5556 ai@100.111.12.103

export PATH="$HOME/.local/bin:$PATH"

GRASPGENX_DIR="${GRASPGENX_DIR:-/home/ai/work/GraspGenX}"
CONFIG_DIR="${CONFIG_DIR:-${GRASPGENX_DIR}/ext/graspgenx_checkpoints/release}"
ASSETS_DIR="${ASSETS_DIR:-${GRASPGENX_DIR}/ext/gripper_descriptions/gripper_descriptions/assets}"
DEFAULT_GRIPPER="${DEFAULT_GRIPPER:-onrobot_RG2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-5556}"
EXTRA_ARGS=("$@")

cd "${GRASPGENX_DIR}"

echo "[start_server] Launching GraspGenX ZMQ server on ${HOST}:${PORT}"
echo "[start_server]   config:          ${CONFIG_DIR}"
echo "[start_server]   assets_dir:      ${ASSETS_DIR}"
echo "[start_server]   default_gripper: ${DEFAULT_GRIPPER}"

exec uv run --extra serve python client-server/graspgenx_server.py \
    --config "${CONFIG_DIR}" \
    --assets_dir "${ASSETS_DIR}" \
    --default_gripper "${DEFAULT_GRIPPER}" \
    --host "${HOST}" \
    --port "${PORT}" \
    "${EXTRA_ARGS[@]}"
