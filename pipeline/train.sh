#!/bin/bash
# Molecule-only fine-tuning from the pretrained molecule GPT. No protein pocket.
#
# ============================ READ THIS FIRST ============================
# Initialising from gpt_model/ with the DEFAULT settings below is broken, and the
# failure is silent: the model trains, the loss falls, and it generates 0% valid
# molecules. Measured at step 0, before any training.
#
# Cause: the GPT was trained with a different decoder architecture than this script
# builds. Three settings disagree, and loading the weights across that gap scrambles
# them:
#                                    GPT     this script
#   decoder_normalize_before          True    False        (pre-norm vs post-norm)
#   activation_fn                    gelu     relu
#   positional embeddings              on      off         (--no-token-positional-embeddings)
#
# Upstream TamGen has the same mismatch and recovers by training on far more data for
# far longer. Our runs are nowhere near long enough.
#
# Two ways out:
#
#   GPT_ARCH=1   Match the GPT's architecture. Verified: 100% valid at step 0.
#                Use this for a pure molecule-only model. The catch is that the
#                resulting decoder NO LONGER matches checkpoints/crossdock_pdb_A10,
#                so you cannot later graft it onto the released pocket encoder.
#
#   Better, if the pocket is where you are heading: do not use this script. Start
#                from the released protein checkpoint, which is already valid and
#                already has a trained pocket encoder:
#                  python pipeline/prepare_molonly_pocket.py -o molonly_pocket
#                  DATA=molonly_pocket/bin INIT=checkpoints/crossdock_pdb_A10/checkpoint_best.pt \
#                    bash pipeline/train_protein.sh --fp16
#                Same architecture end to end, no graft, no mismatch.
#
# See ENGINEERING_NOTES.md, "Why the molecule-only stage produced a broken model".
# =========================================================================
#
# Usage: bash pipeline/train.sh [extra fairseq flags]
#   add --cpu for a CPU run; add --fp16 on GPU
set -ex
cd "$(dirname "$0")/.."
DATA=${DATA:-molonly/bin}
SAVE=${SAVE:-molonly/ckpt}
GPT=${GPT:-gpt_model/checkpoint_best.pt}
EPOCHS=${EPOCHS:-10}
LR=${LR:-1e-5}
GPT_ARCH=${GPT_ARCH:-0}

GPT_ARG=()
if [ -f "$GPT" ]; then GPT_ARG=(--pretrained-gpt-checkpoint "$GPT")
else echo "WARNING: $GPT not found - training from random weights. Output will be meaningless."; fi

# Match the GPT's own decoder wiring so its weights mean what they meant when saved.
ARCH_ARG=(--no-token-positional-embeddings)
if [ "$GPT_ARCH" = "1" ]; then
  ARCH_ARG=(--decoder-normalize-before --activation-fn gelu)
  echo "GPT_ARCH=1: matching the GPT (pre-norm, gelu, positional embeddings ON)."
  echo "            This checkpoint will NOT be graftable onto the released pocket encoder."
elif [ -f "$GPT" ]; then
  echo "WARNING: initialising from the GPT with mismatched architecture."
  echo "         This is known to produce 0% valid molecules. Set GPT_ARCH=1, or see"
  echo "         the header of this script for the recommended path."
fi

# REMOVED vs the stock scripts/train.sh, because there is no pocket:
#   --use-src-coord   (no coordinate files exist)
#   --dist-attn       (MUST go: builds distance-attention layers that the
#                      no-coordinate path then calls with the wrong signature)
#   --move-to-origin --random-rotation   (geometric normalisation, meaningless here)
.venv/bin/python train.py "$DATA" \
  -s tg -t m1 --task translation_coord --arch transformer_3d \
  --share-decoder-input-output-embed \
  --criterion label_smoothed_cross_entropy_with_vae --label-smoothing 0.1 \
  --optimizer adam --adam-betas "(0.9, 0.98)" --adam-eps 1e-06 --clip-norm 0.0 \
  --lr-scheduler inverse_sqrt_es --lr "$LR" --warmup-updates 500 --weight-decay 1e-4 \
  --dropout 0.2 --max-tokens 1024 --batch-size 32 \
  --encoder-layers 4 --encoder-embed-dim 256 --encoder-ffn-embed-dim 1024 --encoder-attention-heads 8 \
  --decoder-layers 12 --decoder-embed-dim 768 --decoder-ffn-embed-dim 3072 --decoder-attention-heads 12 \
  --vae "${ARCH_ARG[@]}" \
  --max-epoch "$EPOCHS" --save-dir "$SAVE" \
  --log-interval 20 --log-format simple "${GPT_ARG[@]}" "$@" 2>&1 | tee -a "$SAVE.log"
