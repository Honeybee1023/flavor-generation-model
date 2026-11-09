#!/bin/bash
# Stage 2: protein-pocket-conditioned fine-tuning.
#
# Fine-tunes on receptor-ligand pairs with the pocket pathway switched back on:
# protein encoder, pocket coordinates, and decoder cross-attention all live.
#
# Starts from the released protein checkpoint by default. That checkpoint is already
# ~95% valid and already has a trained pocket encoder, so there is nothing to graft
# and no architecture mismatch to recover from. Do NOT point INIT at a GPT-initialised
# molecule-only checkpoint -- see ENGINEERING_NOTES.md, "Root cause: the GPT is loaded into the
# wrong decoder architecture".
#
# Usage:
#   DATA=receptor/bin EPOCHS=10 bash pipeline/train_protein.sh --fp16
#
# Sanity-check whatever comes out, and whatever goes in if it is not the released file:
#   python pipeline/sanity_check.py --ckpt "$SAVE/checkpoint_best.pt" --data "$DATA" --coord
#
# Every flag below that differs from pipeline/train.sh was read off the released
# checkpoint's own stored args (checkpoints/crossdock_pdb_A10/checkpoint_best.pt),
# not guessed. Verify with:
#   python -c "import torch;print(vars(torch.load('checkpoints/crossdock_pdb_A10/checkpoint_best.pt',map_location='cpu',weights_only=False)['args']))"
set -ex
cd "$(dirname "$0")/.."

DATA=${DATA:-receptor/bin}
SAVE=${SAVE:-receptor/ckpt}
# Default to the released protein checkpoint. It is already ~95% valid and already has
# a trained pocket encoder, so there is nothing to graft and no architecture mismatch.
# Point INIT at a merge_checkpoint.py output only if you are deliberately testing a
# grafted decoder -- and check it with pipeline/sanity_check.py first.
INIT=${INIT:-checkpoints/crossdock_pdb_A10/checkpoint_best.pt}
EPOCHS=${EPOCHS:-10}
LR=${LR:-1e-5}
VAE_BETA=${VAE_BETA:-0.1}        # released protein model used 0.1; our molecule-only run used 1.0
FREEZE=${FREEZE:-0}              # 1 = train cross-attention only (see note below)

if [ ! -f "$INIT" ]; then
  echo "ERROR: init checkpoint not found: $INIT" >&2
  echo "  Download checkpoints.zip from https://doi.org/10.5281/zenodo.13751391" >&2
  echo "  and unzip it into the repo root." >&2
  exit 1
fi
if [ ! -f "$DATA/train.tg-m1.tg.coord.idx" ]; then
  echo "ERROR: no coordinate data in $DATA." >&2
  echo "  --use-src-coord needs <split>.tg-m1.tg.coord.{bin,idx} in the data dir." >&2
  echo "  Build it with pipeline/prepare_receptor.py; see pipeline/RECEPTOR_FORMAT.md." >&2
  exit 1
fi

# --fix-decoder-params trains only the 12 cross-attention blocks (~19M of 111M
# parameters) and freezes the rest of the molecule writer. Use it if the first
# full run drifts away from the chemistry our molecule-only stage learned.
# Note it also freezes the shared target-token embedding, which the VAE encoder
# borrows from the decoder, so the encoder's trainable count drops by 0.74M too.
FREEZE_ARG=()
if [ "$FREEZE" = "1" ]; then FREEZE_ARG=(--fix-decoder-params); fi

# NOT passed, deliberately:
#   --pretrained-gpt-checkpoint  would overwrite the restored decoder with the generic
#                                molecule GPT and re-initialise every cross-attention
#                                block -- undoing both --restore-file and the trained
#                                pocket pathway. It is also the GPT whose architecture
#                                does not match this one, so it is the single flag most
#                                likely to produce a silently broken run.
.venv/bin/python train.py "$DATA" \
  -s tg -t m1 --task translation_coord --arch transformer_3d \
  --restore-file "$INIT" \
  --reset-optimizer --reset-lr-scheduler --reset-meters --reset-dataloader \
  --share-decoder-input-output-embed \
  --criterion label_smoothed_cross_entropy_with_vae --label-smoothing 0.1 \
  --vae --vae-beta "$VAE_BETA" \
  --use-src-coord --coord-mode raw \
  --dist-attn --dist-decay 3000 \
  --move-to-origin --random-rotation \
  --optimizer adam --adam-betas "(0.9, 0.98)" --adam-eps 1e-06 --clip-norm 0.0 \
  --lr-scheduler inverse_sqrt_es --lr "$LR" --warmup-updates 500 --weight-decay 1e-4 \
  --dropout 0.2 --max-tokens 1024 --batch-size 32 \
  --encoder-layers 4 --encoder-embed-dim 256 --encoder-ffn-embed-dim 1024 --encoder-attention-heads 8 \
  --decoder-layers 12 --decoder-embed-dim 768 --decoder-ffn-embed-dim 3072 --decoder-attention-heads 12 \
  --no-token-positional-embeddings \
  --max-epoch "$EPOCHS" --save-dir "$SAVE" \
  --log-interval 20 --log-format simple \
  "${FREEZE_ARG[@]}" "$@" 2>&1 | tee -a "$SAVE.log"
