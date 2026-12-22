#!/usr/bin/env bash
# Source at the repository root before cargo on Apple Silicon.
set -euo pipefail
[[ $(uname -sm) == 'Darwin arm64' ]] || exit 2
export VM_DEPS="$PWD/target/native" MLX_RS_METAL_PATH="$PWD/target/metal"
export MACOSX_DEPLOYMENT_TARGET=14.0 CMAKE_BUILD_PARALLEL_LEVEL=3 CARGO_BUILD_JOBS=3
export CMAKE_TOOLCHAIN_FILE="$PWD/research/mlx/offline.cmake"
mkdir -p "$VM_DEPS"
pushd "$VM_DEPS" >/dev/null
fetch() {
    [[ -f $1 ]] || curl -fsSL --retry 2 "$2" -o "$1"
    echo "$3  $1" | shasum -c -a 256
    if [[ $1 == *.zip ]]; then unzip -oq "$1"; else tar xf "$1"; fi
}
fetch mlx.tgz https://codeload.github.com/ml-explore/mlx/tar.gz/refs/tags/v0.32.2 bf892386ccac1d249acc9da21574fd7b95a995f4c58b03310105fe05f077b175
fetch json.tgz https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3 0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406
fetch fmt.tgz https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/12.1.0 ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea
fetch gguf.tgz https://codeload.github.com/antirez/gguf-tools/tar.gz/8fa6eb65236618e28fd7710a0fba565f7faa1848 9e30bc1eb82cc2231150d39ce37dcdd6f844d6994fba18da83fc537a487ba86f
fetch metal.zip https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip 4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4

popd >/dev/null
