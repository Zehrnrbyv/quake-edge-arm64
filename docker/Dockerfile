# Cross-compilation + emulation environment for quake-edge
# Host (x86_64) -> Target (ARM64 / AArch64 Linux), tested with QEMU user-mode.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-aarch64-linux-gnu \
        libc6-dev-arm64-cross \
        qemu-user \
        make \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Tell QEMU where the ARM64 dynamic loader/libraries live
ENV QEMU_LD_PREFIX=/usr/aarch64-linux-gnu

WORKDIR /work
