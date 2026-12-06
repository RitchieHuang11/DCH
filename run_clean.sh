#!/usr/bin/env bash
# REVIEW-STAGE PARTIAL SOURCE: core methods are omitted; this launcher cannot reproduce results.
set -e
cd "$(dirname "$0")"

for dataset in coco nuswide flickr25k; do
    for k_bit in 16 32 64; do
        extra_args=()
        if [ "$dataset" = nuswide ]; then
            extra_args+=(--caption-file caption.txt)
        fi
        if [ -n "${CLIP_PATH:-}" ]; then
            extra_args+=(--clip-path "$CLIP_PATH")
        fi

        "${PYTHON_BIN:-python}" main.py --is-train \
            --dataset "$dataset" \
            --k-bit "$k_bit" \
            --result-name "Result_DCH_${dataset}_${k_bit}" \
            "${extra_args[@]}"
    done
done
