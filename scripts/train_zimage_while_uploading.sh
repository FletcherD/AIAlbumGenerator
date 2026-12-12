#!/bin/bash
# On a rented machine: train the Z-Image cover LoRA in rounds on the covers that have arrived so far,
# picking up new arrivals each round, until TOTAL_STEPS. Extra arguments go to the trainer.
#   scripts/train_zimage_while_uploading.sh TOTAL_STEPS [trainer options]
set -u
TOTAL_STEPS=$1; shift
ROUND_STEPS=1000
cd "$(dirname "$0")/.."
OUT=/workspace/album-cover-zimage-lora

while true; do
    last=$(ls -d $OUT/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1)
    step=${last:-0}
    [ "$step" -ge "$TOTAL_STEPS" ] && break
    if [ -e /workspace/UPLOAD_DONE ]; then target=$TOTAL_STEPS; else target=$((step + ROUND_STEPS)); fi
    [ "$target" -gt "$TOTAL_STEPS" ] && target=$TOTAL_STEPS
    echo "=== $(date +%T) round: step $step -> $target"
    uv run python -m albumgen.train.artwork_zimage --only-present --manifest /workspace/coverManifest.jsonl \
        --image-dir /workspace/covers --output-dir $OUT --max-train-steps "$target" "$@" || { echo "trainer failed"; exit 1; }
done
echo "=== $(date +%T) training complete at step $TOTAL_STEPS"
