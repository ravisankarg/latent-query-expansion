#!/usr/bin/env bash
# Use a fresh work directory outside the source checkout.
set -euo pipefail
work=$(realpath -m "${1:?provide a new work directory}")
cd "$(dirname "$0")"
case "$work/" in
    "$(realpath ../..)/"*) echo "Choose a work directory outside the repository" >&2; exit 1;;
esac
if [[ -e "$work/runs" || -e "$work/inputs" ]]; then
    echo "Use a fresh work directory. Existing inputs or runs found." >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
python test_round.py
python fetch.py "$work"
python snapshot.py "$work" nfcorpus scifact arguana scidocs
python stress.py "$work"
sets=(nfcorpus nfcorpus_dev nfcorpus_train scifact scifact_train arguana)
for run in first second; do
    module=policy
    if [[ "$run" == second ]]; then module=competition; fi
    python predict.py "$work" "$run" --module "$module" "${sets[@]}"
    python evaluate.py "$work" "$run" audit "${sets[@]}"
done
for run in first second; do
    python evaluate.py "$work" "$run" score main stress
done
python replay.py "$work" "${sets[@]}"
python clustered.py "$work" main stress
python permutation.py "$work" "${sets[@]}"
python score_shuffle.py "$work" main stress
python predict.py "$work" first scidocs
python evaluate.py "$work" first audit scidocs
python replay.py "$work" scidocs
python evaluate.py "$work" first score transfer
python diagnostics.py "$work" main stress transfer
python collect.py "$work"
python check_results.py "$work/report"
