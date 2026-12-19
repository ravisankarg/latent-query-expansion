#!/usr/bin/env bash
set -euo pipefail
work=$(realpath -m "${1:?provide a work directory outside the checkout}")
cd "$(dirname "$0")"
case "$work/" in
    "$(realpath ../..)/"*) echo "Use a directory outside the repository" >&2; exit 1;;
esac
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python test_analyzer.py
python fetch_encoder.py "$work"
python fetch_tests.py "$work"
python prepare_tests.py "$work"
python rank_tests.py "$work"
mapfile -t sets < <(python -c 'from fetch_tests import SETS; print(*SETS, sep="\n")')
python ../round-05/evaluate.py "$work/multilingual" release audit "${sets[@]}"
python score_tests.py "$work"
python compare_stems.py "$work"
python check_multilingual.py "$work/multilingual/runs/release"
python verify_scores.py "$work"
