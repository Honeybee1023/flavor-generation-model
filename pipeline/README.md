# Molecule-only TamGen pipeline

Everything needed to fine-tune TamGen's molecule writer on a SMILES list, with no
protein pocket. Tested end to end on CPU.

## Terms
- **SMILES** — a molecule written as a line of text.
- **Checkpoint** — a saved file of a model's learned settings.
- **Fine-tuning** — extra training of an already-trained model on a narrower set.

## One-time setup
```bash
bash pipeline/setup_env.sh
```
Builds a Python 3.9 environment and applies two fixes (both explained in the script).

## Get the checkpoints  ← THE ONLY BLOCKING STEP
Download from https://doi.org/10.5281/zenodo.13751391 — `gpt_model.zip` and
`checkpoints.zip` — and unzip both into the repo root:
```
gpt_model/checkpoint_best.pt          <- the pretrained molecule writer. Required.
gpt_model/dict.txt
checkpoints/crossdocked_model/checkpoint_best.pt   <- full protein-aware model (baseline only)
```
Without `gpt_model/`, training starts from random weights and the output is meaningless.

## Run
```bash
# 1. prepare data (auto-detects columns, validates, dedups on structure, splits)
.venv/bin/python pipeline/prepare_data.py COCONUT.smi -o molonly --max-n 25000

# 2. binarize
.venv/bin/python preprocess.py -s tg -t m1 --workers 4 \
  --trainpref molonly/src/train --validpref molonly/src/valid --testpref molonly/src/test \
  --destdir molonly/bin --srcdict dict/dict.tg.txt --tgtdict dict/dict.m1.txt

# 3. train           (add --cpu for CPU, --fp16 on GPU)
EPOCHS=10 bash pipeline/train.sh --fp16

# 4. generate
BEAM=20 bash pipeline/generate.sh

# 5. score  -> molonly/results/{summary,molecules}.csv 
.venv/bin/python pipeline/evaluate.py molonly/gen.log --train molonly/train_smiles.txt -o molonly/results
```

## Useful knobs
| Variable | Default | Meaning |
| --- | --- | --- |
| `EPOCHS` | 10 | passes over the data. Small dataset -> keep low. |
| `LR` | 1e-5 | learning rate. Lower than the repo default (3e-5) because our set is small. |
| `BETA` | 1.0 | randomness at generation. Raise for more variety. |
| `BEAM` | 20 | candidates per input. |
| `--max-n` | all | subsample size in `prepare_data.py`. |
| `--strip-stereo` | off | drop stereochemistry if we decide to. |

Add `--fix-decoder-params` to `train.sh` to freeze the molecule writer and train only the
bridge layers — the main defence against memorising a small dataset.

## Flags deliberately removed from the stock `scripts/train.sh`
There is no protein pocket, so these must not be passed:
- `--use-src-coord` — no coordinate files exist
- `--dist-attn` — **must be removed.** It builds distance-attention layers, and the
  no-coordinate code path then calls them with the wrong signature. The error is
  `forward() missing 1 required positional argument: 'mask'`, which points nowhere useful.
- `--move-to-origin`, `--random-rotation` — geometric normalisation, meaningless here

## What's verified
- data prep: column sniffing, header detection, RDKit validation, InChIKey dedup, salt removal
- binarize: 0.0% unknown tokens
- train: loss falls, checkpoints save
- generate: runs, writes output
- evaluate: validity / uniqueness / novelty / internal diversity / NP score, and it
  survives a run that produces zero valid molecules

## What is NOT verified
Anything involving the real pretrained checkpoint — it has never been downloaded.
Until it is, every number this pipeline produces comes from random weights and means nothing.
