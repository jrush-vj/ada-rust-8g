#!/bin/sh
# Builds and runs the Goose and Rust kernels on one P-core.
set -eu
cd "$(dirname "$0")"
GOOSE="${GOOSE:-$HOME/ada-engine/third_party/goose/build/goose}"
"$GOOSE" build -o /tmp/q8dot_goose q8dot.goose
rustc --edition 2021 -C opt-level=3 -C target-cpu=native -o /tmp/q8dot_rust q8dot.rs
taskset -c 0 /tmp/q8dot_goose
taskset -c 0 /tmp/q8dot_rust
