#!/bin/bash
# Generate molecules for a protein pocket.
#
# Usage:
#   DATA=receptor/bin CKPT=receptor/ckpt/checkpoint_best.pt bash pipeline/generate_protein.sh
#
# Flags follow upstream TamGen's own recipe for generating against a single pocket
# (customized_example/generator-7vh8.sh in the microsoft/TamGen repo, which is not
# vendored here).
#
# --use-src-coord is required HERE as well as at training time. It is read by the
# task, not the model: without it the task never opens <split>.tg-m1.tg.coord and
# the pocket geometry is silently dropped, so generation still "works" but the
# coordinates are ignored. The architecture flags (--dist-attn and the layer sizes)
# are NOT passed, because generate.py rebuilds the model from the checkpoint's own
# stored args.
#
# CONDITIONED=1 adds --gen-vae, which routes a reference ligand through the VAE
# encoder, so output stays in the neighbourhood of a known binder. It needs real
# SMILES in the .m1 column of the generation split. Leave it off for a receptor
# with no reference ligand: z is then drawn from noise and generation is
# unconditioned, steered only by the pocket.
set -ex
cd "$(dirname "$0")/.."

DATA=${DATA:-receptor/bin}
CKPT=${CKPT:-receptor/ckpt/checkpoint_best.pt}
OUT=${OUT:-receptor/gen.log}
SUBSET=${SUBSET:-test}
BEAM=${BEAM:-20}
BETA=${BETA:-1.0}
SEED=${SEED:-42}
CONDITIONED=${CONDITIONED:-0}

VAE_ARG=()
if [ "$CONDITIONED" = "1" ]; then VAE_ARG=(--gen-vae); fi

mkdir -p "$(dirname "$OUT")"

.venv/bin/python generate.py "$DATA" \
  -s tg -t m1 --task translation_coord --path "$CKPT" \
  --gen-subset "$SUBSET" --beam "$BEAM" --nbest "$BEAM" \
  --max-tokens 1024 --max-len-b 512 \
  --use-src-coord \
  --seed "$SEED" --sample-beta "$BETA" \
  "${VAE_ARG[@]}" "$@" > "$OUT"
echo "wrote $OUT"
grep -c '^H-' "$OUT" | sed 's/^/generated molecules: /'
