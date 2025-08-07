#!/usr/bin/env bash
set -euo pipefail

# Force local display
export DISPLAY=:0
export SDL_VIDEO_X11_NOSHMPARAM=1
export KIVY_GL_BACKEND=gl

# NVIDIA EGL override
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra-egl:/usr/local/cuda/lib64
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

if [ -z "${INSIDE_CONTAINER:-}" ]; then
  echo "Launching inside Docker container..."

  # change 'i' to 'it' when running docker container outside of entry.sh
  docker run -i --rm \
    --net=host \
    --ipc=host \
    --runtime nvidia \
    --device /dev/input \
    --privileged \
    -e DISPLAY="$DISPLAY" \
    -e SDL_VIDEO_X11_NOSHMPARAM=1 \
    -e INSIDE_CONTAINER=1 \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e __EGL_VENDOR_LIBRARY_FILENAMES="$__EGL_VENDOR_LIBRARY_FILENAMES" \
    -e LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
    -v /usr/lib/aarch64-linux-gnu/tegra:/usr/lib/aarch64-linux-gnu/tegra:ro \
    -v /usr/lib/aarch64-linux-gnu/tegra-egl:/usr/lib/aarch64-linux-gnu/tegra-egl:ro \
    -v /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro \
    -v /lib/aarch64-linux-gnu/libEGL.so.1:/lib/aarch64-linux-gnu/libEGL.so.1:ro \
    -v /lib/aarch64-linux-gnu/libGLESv2.so.2:/lib/aarch64-linux-gnu/libGLESv2.so.2:ro \
    -v /lib/aarch64-linux-gnu/libGLESv1_CM.so.1:/lib/aarch64-linux-gnu/libGLESv1_CM.so.1:ro \
    -v /lib/aarch64-linux-gnu/libGL.so.1:/lib/aarch64-linux-gnu/libGL.so.1:ro \
    -v /lib/aarch64-linux-gnu/libGLX.so.0:/lib/aarch64-linux-gnu/libGLX.so.0:ro \
    -v /lib/aarch64-linux-gnu/libGLdispatch.so.0:/lib/aarch64-linux-gnu/libGLdispatch.so.0:ro \
    -v /usr/lib/aarch64-linux-gnu/libGLdispatch.so.0.0.0:/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0.0.0:ro \
    -v /lib/aarch64-linux-gnu/dri:/lib/aarch64-linux-gnu/dri:ro \
    -v "$PWD":/app \
    -w /app \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME/.Xauthority":/root/.Xauthority:rw \
    amiga-camera-detection \
    bash ./entry.sh

  exit 0
fi

# Run the Kivy app
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$DIR/models/yolo11n.engine"
exec python3 "$DIR/src/main.py" \
  --service-config "$DIR/service_config.json" \
  --engine "$ENGINE"
