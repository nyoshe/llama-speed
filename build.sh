#!/usr/bin/env sh
# Build and place the executable at the repo root.
set -e
cd "$(dirname "$0")"
cargo build --release
cp target/release/llama-speed ./llama-speed
echo "built ./llama-speed"