#!/usr/bin/env bash
# Download the MonoUNI Rope3D checkpoint and its original configuration.
set -euo pipefail

if [[ $# -gt 1 || ${1:-} == -h || ${1:-} == --help ]]; then
    echo "Usage: bash download_weights.sh [output_directory] (default: checkpoints)"
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi

base_url=https://huggingface.co/JiaJinrang/MonoUNI/resolve/main
output_dir=${1:-checkpoints}
if command -v sha256sum >/dev/null; then
    checksum=(sha256sum)
elif command -v shasum >/dev/null; then
    checksum=(shasum -a 256)
else
    echo "Install sha256sum or shasum to verify the downloads." >&2
    exit 1
fi

mkdir -p -- "$output_dir"
cd -- "$output_dir"
tmp=$(mktemp -d .monouni.XXXXXXXX)
trap 'rm -f "$tmp/download"; rmdir "$tmp"' EXIT

download() {
    local name=$1 expected=$2 actual
    if [[ -e $name || -L $name ]]; then
        if [[ ! -f $name ]]; then
            echo "Expected a file at $PWD/$name." >&2
            return 1
        fi
        actual=$("${checksum[@]}" < "$name")
        if [[ ${actual%% *} != "$expected" ]]; then
            echo "Keeping modified file $PWD/$name. Choose a different output directory." >&2
            return 1
        fi
        echo "Already verified: $name"
        return
    fi

    echo "Downloading $name"
    curl --fail --location --show-error --progress-bar --retry 3 --connect-timeout 20 \
        --output "$tmp/download" "$base_url/$name"
    actual=$("${checksum[@]}" < "$tmp/download")
    if [[ ${actual%% *} != "$expected" ]]; then
        echo "SHA-256 verification failed for $name." >&2
        return 1
    fi
    mv -n "$tmp/download" "$name"
    if [[ -e $tmp/download ]]; then
        echo "Another file appeared at $PWD/$name during the download." >&2
        return 1
    fi
}

download monouni_rope3d_retrained_epoch_150.pth 38ac1748de4a5cf97669c3f2f14fef8673c662f2c6565caf75cd3cc37e049caa
download config.yaml 9288449fe6fa3f6820b810a054f4aece9ef324ca453a74d44fd016358c066f72
echo "Verified the checkpoint and config.yaml in $PWD"
