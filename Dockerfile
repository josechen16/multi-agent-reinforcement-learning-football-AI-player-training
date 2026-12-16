FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SDL_VIDEODRIVER=dummy
ENV SDL_AUDIODRIVER=dummy
ENV CMAKE_BUILD_PARALLEL_LEVEL=2
ENV MAKEFLAGS="-j2"

RUN apt-get update && apt-get install -y \
    git \
    cmake \
    build-essential \
    python3 \
    python3-dev \
    python3-pip \
    libgl1-mesa-dev \
    libsdl2-dev \
    libsdl2-image-dev \
    libsdl2-ttf-dev \
    libsdl2-gfx-dev \
    libboost-all-dev \
    libdirectfb-dev \
    libst-dev \
    mesa-utils \
    xvfb \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install \
    pip==23.3.2 \
    setuptools==65.5.0 \
    wheel==0.38.4

RUN python3 -m pip install \
    numpy==1.23.5 \
    gym==0.21.0 \
    pygame==2.5.2 \
    opencv-python==4.8.1.78 \
    psutil \
    absl-py

COPY football /opt/football

RUN cd /opt/football && \
    python3 -m pip install --no-build-isolation --no-deps .

WORKDIR /workspace
