#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-data/model}"
DFLASH2_DIR="${2:-data/dflash2}"
WORK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "${SDK:-}" ]]; then
  if [[ -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk ]]; then
    SDK="/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk"
  else
    SDK="$(xcrun --show-sdk-path 2>/dev/null || echo /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk)"
  fi
fi
PY="${PYTHON:-python3}"

cd "$WORK_DIR"
echo "Building libqwen4.dylib with SDK=$SDK..."
clang -O3 -fPIC -isysroot "$SDK" -c b70_native.c -o b70_native.o
clang++ -O3 -std=c++17 -shared -fPIC -isysroot "$SDK" \
  b70_native.o qwen4_engine.cpp -o libqwen4.dylib \
  -lm -ldl -lpthread -framework CoreFoundation

echo "Packing qwen4_manifest.bin from MODEL_DIR=$MODEL_DIR DFLASH2_DIR=$DFLASH2_DIR..."
"$PY" build_manifest_qwen4.py --model-dir "$MODEL_DIR" --dflash2-dir "$DFLASH2_DIR" --b70-dir "$WORK_DIR"
echo "Build complete!"
