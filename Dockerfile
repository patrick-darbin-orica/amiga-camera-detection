FROM nvcr.io/nvidia/l4t-ml:r35.2.1-py3
WORKDIR /app

# Copy models
COPY models /app/models

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      python3-opencv \
      libjpeg-turbo8 libjpeg-turbo8-dev \
      libglvnd0 \
      libnvidia-gl-535 \
      libnvidia-egl-wayland1 \
      libmtdev1 && \
    rm -rf /var/lib/apt/lists/*


# Copy source
COPY . /app

# Python dependencies
RUN pip3 install --no-cache-dir --no-deps --prefer-binary -v --upgrade \
      'grpcio>=1.64.1' \
      farm-ng-core \
      PyTurboJPEG \
      kivy \
      ultralytics


CMD ["bash"]
