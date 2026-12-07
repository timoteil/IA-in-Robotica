#!/usr/bin/env bash
set -euo pipefail

# Allow student laptops on Wi-Fi "Robotica" (10.23.9.0/24) to reach the GraspGenX ZMQ relay.
PORT="${1:-5556}"
IFACE="${2:-wlo1}"
SUBNET="${3:-10.23.9.0/24}"

echo "Opening UFW TCP port ${PORT} on interface ${IFACE} for subnet ${SUBNET}..."
sudo ufw allow in on "${IFACE}" from "${SUBNET}" to any port "${PORT}" proto tcp comment "GraspGenX student relay"
sudo ufw status numbered
