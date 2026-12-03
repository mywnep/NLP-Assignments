#!/bin/sh
set -eu
# Pass the KenLM source directory and its CMake build directory.
src=${1:?Usage: build.sh KENLM_SOURCE KENLM_BUILD}
build=${2:?Missing KenLM build directory}
order=$(sed -n 's/^KENLM_MAX_ORDER:.*=//p' "$build/CMakeCache.txt")
cd "$(dirname "$0")"
g++ -std=c++17 -O2 -DKENLM_MAX_ORDER="${order:-6}" -I"$src" compare.cpp \
  -L"$build/lib" -lkenlm -lkenlm_util -lz -lbz2 -llzma -lboost_program_options -lboost_thread -pthread -o compare
