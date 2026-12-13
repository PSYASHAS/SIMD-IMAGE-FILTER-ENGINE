#!/usr/bin/env bash
# Phase 0 toolchain installation script for Ubuntu / WSL2 (x86-64)
set -euo pipefail

sudo apt-get update
sudo apt-get install -y build-essential nasm gcc make gdb imagemagick

echo "=== Toolchain Versions ==="
nasm -v
gcc --version | head -n 1
make --version | head -n 1
gdb --version | head -n 1
convert --version | head -n 1 || magick --version | head -n 1 || true
