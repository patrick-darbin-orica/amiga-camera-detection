#!/usr/bin/env bash
set -euo pipefail

export KIVY_WINDOW=eglfs
export KIVY_GL_BACKEND=gles

# If we’re not inside the Docker container yet, launch it:
if [ -z "${INSIDE_CONTAINER:-}" ]; then
  docker run -it --rm \
    --runtime nvidia \
    --privileged \
    --device /dev/fb0 \
    --device /dev/input/event1 \
    -e INSIDE_CONTAINER=1 \
    -e KIVY_WINDOW=eglfs \
    -e KIVY_GL_BACKEND=gles \
    -v "$(pwd)":/app:ro \
    -w /app \
    -e DISPLAY="$DISPLAY" \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME/.Xauthority":/root/.Xauthority:rw \
    amiga-camera-detection \
    bash ./entry.sh

  exit 0
fi

# ────────────────────────────────────────────────────
# From here on we *are* inside the container:
# ────────────────────────────────────────────────────
# (EGLFS / GLES already exported via -e flags)

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$DIR/models/yolov8n.engine"

exec python3 "$DIR/src/main.py" \
  --service-config "$DIR/service_config.json" \
  --engine "$ENGINE"
