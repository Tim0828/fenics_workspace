# Project image: the supplied FEniCS/DOLFINx image plus our own packages.
# Used both by the VS Code dev container (CPU) and for remote GPU training
# (see compose.yaml and .devcontainer/README.md).
#
# Pin the base image by digest once known, e.g. run on the host:
#   docker image inspect --format '{{index .RepoDigests 0}}' steinkfstoter/adt:latest
# and replace the tag below with  docker.io/steinkfstoter/adt@sha256:<digest>
FROM docker.io/steinkfstoter/adt:latest

# PyTorch wheel index: "cpu" for local development, "cu126" for NVIDIA GPUs
# (cu126 wheels need a host driver supporting CUDA >= 12.6; the remote
# machine's driver supports 12.8). Keep TORCH_VERSION identical for both.
ARG TORCH_INDEX=cpu
ARG TORCH_VERSION=2.14.1

# /dolfinx-env is owned by root and the image has no sudo, so install as root.
USER root

RUN /dolfinx-env/bin/python -m pip install --no-cache-dir \
        "torch==${TORCH_VERSION}" \
        --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}"

COPY requirements.txt /tmp/requirements.txt
RUN /dolfinx-env/bin/python -m pip install --no-cache-dir \
        -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

USER ubuntu
