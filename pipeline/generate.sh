#!/bin/bash
# Generate molecules from a molecule-only checkpoint. No --use-src-coord.
set -ex
cd "$(dirname "$0")/.."
DATA=${DATA:-molonly/bin}
CKPT=${CKPT:-molonly/ckpt/checkpoint_best.pt}
OUT=${OUT:-molonly/gen.log}
BEAM=${BEAM:-20}
BETA=${BETA:-1.0}      # VAE randomness dial; raise for more diverse output
SEED=${SEED:-42}

.venv/bin/python generate.py "$DATA" \
  -s tg -t m1 --task translation_coord --path "$CKPT" \
  --gen-subset test --beam "$BEAM" --nbest "$BEAM" \
  --max-tokens 1024 --max-len-b 512 \
  --seed "$SEED" --sample-beta "$BETA" "$@" > "$OUT"
echo "wrote $OUT"
