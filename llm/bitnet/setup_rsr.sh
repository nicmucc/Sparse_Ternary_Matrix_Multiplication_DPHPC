#!/usr/bin/env bash
# Prepare the optional upstream BitNet integration at the revision in third_party/README.md.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
checkout="$root/build/rsr-core"
revision=99bcccded70416839f1ef1fc6d58726c507d1fb9
if [[ ! -e "$checkout" ]]; then
    git clone --no-checkout https://github.com/UIC-InDeXLab/RSR-core.git "$checkout"
    git -C "$checkout" checkout --detach "$revision"
fi
if [[ $(git -C "$checkout" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected RSR-core $revision in $checkout" >&2
    exit 1
fi
# The upstream Python modules load these four libraries even on the CUDA path.
make -C "$checkout/kernels/bit_1_58/cpu" CFLAGS="-O3 -Wall" \
    rsr_ternary_prep.so rsr_ternary_prep_nonsquare.so rsr_ternary_v3_1.so rsr_ternary_v3_3.so
