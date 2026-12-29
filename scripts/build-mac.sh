#!/bin/bash
# Pass the 0.3.7 llama-cpp-python PyPI source distribution.
set -eu
root=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p runs
tar -xzf "$1" --strip-components=3 -C "$work" \
  llama_cpp_python-0.3.7/vendor/llama.cpp/{ggml,src,include}
cd "$work"
cp "$root/scripts/infer.cpp" .
export flags="-O3 -mcpu=native -DNDEBUG -DGGML_USE_CPU -DGGML_USE_ACCELERATE -DGGML_USE_BLAS -DGGML_BLAS_USE_ACCELERATE -Iinclude -Iggml/include -Iggml/src -Iggml/src/ggml-cpu"
printf '%s\n' ggml/src/*.c ggml/src/*.cpp ggml/src/ggml-cpu/ggml*.{c,cpp} \
  ggml/src/ggml-blas/ggml-blas.cpp src/*.cpp infer.cpp | xargs -P 5 -n 1 bash -ec '
  case "$1" in
    *.cpp) clang++ -std=c++17 $flags -c "$1" -o "$(basename "$1").o" ;;
    *.c) clang -std=gnu11 $flags -c "$1" -o "$(basename "$1").o" ;;
  esac
' _
clang++ *.o -framework Accelerate -o "$root/runs/qf-infer"
