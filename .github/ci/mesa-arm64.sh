#!/usr/bin/env bash
set -euo pipefail

export CC="ccache clang" CXX="ccache clang++"
export CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}"
export CCACHE_COMPILERCHECK=content
export CCACHE_NAMESPACE=mesa-asahi

meson setup build \
  -Dgallium-drivers=asahi -Dvulkan-drivers=asahi \
  -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim
meson compile -C build
meson test -C build --suite asahi --suite poly --num-processes "$(nproc)" --print-errorlogs
ccache --show-stats
