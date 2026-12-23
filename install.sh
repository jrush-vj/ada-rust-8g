#!/usr/bin/env bash
# ada-rust-8g installer: checks this machine, builds ada for its GPU and installs the `ada` command.
#
#   curl -fsSL https://raw.githubusercontent.com/jrush-vj/ada-rust-8g/main/install.sh | bash
#   bash install.sh --service /path/to/model-00001-of-00002.gguf [--ple /path/to/PLE.gguf]
#     (--ple pairs a model published without per_layer_token_embd.weight with its standalone PLE GGUF)
#
# Environment: ADA_SRC (where the source goes, default ~/.local/share/ada-rust-8g),
#              PREFIX (where `ada` goes, default ~/.local/bin), CUDA_PATH, ADA_CUDA_ARCH (e.g. sm_89).
set -euo pipefail

REPO="https://github.com/jrush-vj/ada-rust-8g.git"
SRC="${ADA_SRC:-$HOME/.local/share/ada-rust-8g}"
PREFIX="${PREFIX:-$HOME/.local/bin}"
SERVICE_MODEL=""
SERVICE_PLE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --service) SERVICE_MODEL="${2:?give the model file after --service}"; shift 2 ;;
        --ple) SERVICE_PLE="${2:?give the standalone PLE table file after --ple}"; shift 2 ;;
        *) echo "install.sh: unknown option $1 (usage: install.sh [--service MODEL.gguf [--ple PLE.gguf]])" >&2; exit 2 ;;
    esac
done
[ -z "$SERVICE_PLE" ] || [ -n "$SERVICE_MODEL" ] || { echo "install.sh: --ple pairs with --service MODEL.gguf" >&2; exit 2; }

ok()   { printf '  \033[32mâœ“\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31mâœ—\033[0m %s\n' "$*" >&2; exit 1; }

echo "ada-rust-8g: checking this machine"

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "needs Linux on x86_64"
ok "Linux x86_64"

command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi not found)"
IFS=, read -r GPU VRAM CAP < <(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1)
CAP="${CAP// /}"
[ "${CAP%%.*}" -ge 8 ] || die "GPU $GPU has compute capability $CAP: ada needs 8.0 or newer (RTX 30 series and later)"
ok "GPU $GPU,${VRAM} MiB VRAM, compute $CAP"
[ "${VRAM// /}" -ge 7500 ] || warn "less than 8 GB of VRAM: the expert cache will be small"

grep -qw avx2 /proc/cpuinfo || die "the CPU has no AVX2 (needed for the CPU expert kernels)"
ok "CPU $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) threads, AVX2"

RAM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
ok "RAM ${RAM_GB} GiB"
[ "$RAM_GB" -ge 20 ] || warn "under 20 GiB of RAM: Qwen4-35B-A3B's experts will partly stream from disk (slower)"

NVCC="$(command -v nvcc || true)"
for d in "${CUDA_PATH:-}" /usr/local/cuda /opt/cuda; do
    [ -z "$NVCC" ] && [ -n "$d" ] && [ -x "$d/bin/nvcc" ] && NVCC="$d/bin/nvcc"
done
[ -n "$NVCC" ] || die "CUDA toolkit not found: install it (nvcc), e.g. 'sudo apt install nvidia-cuda-toolkit' or from developer.nvidia.com/cuda-downloads"
export CUDA_PATH="${CUDA_PATH:-$(dirname "$(dirname "$NVCC")")}"
ok "CUDA $("$NVCC" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p') at $CUDA_PATH"

if ! command -v cargo >/dev/null; then
    [ -x "$HOME/.cargo/bin/cargo" ] || {
        echo "  installing Rust (rustup, for this user only)"
        curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    }
    export PATH="$HOME/.cargo/bin:$PATH"
fi
ok "Rust $(cargo --version | cut -d' ' -f2)"

echo "ada-rust-8g: building"
if [ -f Cargo.toml ] && grep -q '^name = "ada"' Cargo.toml; then
    SRC="$(pwd)"
elif [ -d "$SRC/.git" ]; then
    git -C "$SRC" pull --ff-only -q
else
    git clone -q --depth 1 "$REPO" "$SRC"
fi
(cd "$SRC" && cargo build --release --locked)
mkdir -p "$PREFIX"
install -m 755 "$SRC/target/release/ada" "$PREFIX/ada"
ok "installed $PREFIX/ada"
case ":$PATH:" in *":$PREFIX:"*) ;; *) warn "$PREFIX is not on your PATH: add it to your shell profile" ;; esac

if [ -n "$SERVICE_MODEL" ]; then
    [ -f "$SERVICE_MODEL" ] || die "model file not found: $SERVICE_MODEL"
    [ -z "$SERVICE_PLE" ] || [ -f "$SERVICE_PLE" ] || die "PLE table not found: $SERVICE_PLE"
    EXEC_START="\"$PREFIX/ada\" serve \"$SERVICE_MODEL\" 127.0.0.1:8095"
    [ -z "$SERVICE_PLE" ] || EXEC_START="$EXEC_START --ple \"$SERVICE_PLE\""
    mkdir -p "$HOME/.config/systemd/user"
    cat > "$HOME/.config/systemd/user/ada.service" <<EOF
[Unit]
Description=ada-rust-8g OpenAI-compatible server

[Service]
ExecStart=$EXEC_START
Restart=on-failure
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now ada.service
    ok "service started: http://127.0.0.1:8095/v1 (logs: journalctl --user -u ada -f)"
fi

cat <<EOF

Done. Next:
  1. Get Qwen4-35B-A3B as GGUF (UD-IQ4_XS recommended for 8 GB GPUs; keep both parts in one folder).
  2. ada doctor /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf     # what ada found and will use
  3. ada serve  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 127.0.0.1:8095
     then point any OpenAI client at http://127.0.0.1:8095/v1 (model: qwen4-ada-mtp)
EOF
