# Pipeline

Everything needed to run the model, in two modes: **molecule-only** (fine-tune the
molecule writer on a SMILES list, no protein) and **pocket-conditioned** (generate for
a receptor binding site). Tested end to end on CPU.

Molecule-only came first and the sections below are written in that order, but the
project is no longer molecule-only — see "Stage 2: pocket conditioning".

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

## Choosing epochs and learning rate

`EPOCHS` defaults to 10, but 10 is an upper bound, not a target. On a small fine-tuning
set the model reaches its best validation loss early and then degrades, and the
degradation has a visible signature in the generated molecules: median SMILES length
grows, runs of a single repeated letter get longer, and ring fraction falls. A run where
median length roughly doubles between the start and the end of training has overfit,
whatever the final loss says.

Two things follow.

**The best checkpoint is already saved for you.** `checkpoint_best.pt` is written
whenever validation loss improves (`fairseq/checkpoint_utils.py`), so if validation loss
bottomed at epoch 1 then `checkpoint_best.pt` *is* epoch 1. Generating from
`checkpoint_last.pt` instead gives the overfit model. If generation output looks degraded
after a long run, check which file was passed to `--path` before changing anything else.

**If the best epoch is 1, the learning rate is probably too high for the dataset.** The
scheduler is `inverse_sqrt_es` with `--warmup-updates 500`, so the learning rate is still
ramping up for the first 500 updates. Count the updates in one epoch (the training log
prints them). If one epoch is fewer than 500 updates, the best checkpoint was reached
*before the learning rate ever peaked* — the useful learning all happened during warmup,
and the configured `LR` is too high. Halve `LR` and re-check, rather than adding epochs.

**Early stopping is already on, but its bar is very low.** `--patience` defaults to 2 and
is implemented by the `inverse_sqrt_es` scheduler rather than by core fairseq
(`fairseq/optim/lr_scheduler/inverse_sqrt_es_schedule.py`), which is why it does not
appear in `fairseq/options.py`. Training halts once validation loss fails to improve for
`patience + 1` consecutive epochs — the scheduler sets the learning rate to `-inf`, which
drops it below `--min-lr` and ends the run. "Improve" is a *relative* test: the new loss
must beat the best by more than 0.01%. That is a low bar, so a run that drifts downward
by a hair each epoch will never stop on its own. Lower `--patience` to 0 or 1 to make it
bite sooner.

Set `EPOCHS` deliberately, and run `sanity_check.py` on the result:

```bash
.venv/bin/python pipeline/sanity_check.py --ckpt receptor/ckpt/checkpoint_best.pt \
    --data receptor/bin --coord --cpu
```

It reports median length, median longest repeated run, and ring fraction, which are the
three numbers that move when a run has trained too long.

**Do not tune epochs or learning rate on validation loss alone.** Our molecule-only run
(`molonly_v2/ckpt.log`) is the counter-example: validation loss fell monotonically for all
ten epochs, 3.957 -> 3.493, so early stopping never fired and every loss-based criterion
was satisfied. That checkpoint generated **0% valid molecules**. Loss is measured with the
correct answer fed in one token at a time; it cannot see a model that falls apart when it
has to write unaided. Any epoch or learning-rate comparison has to be scored by generating
from each candidate checkpoint, not by reading the loss curve.

## Flags deliberately removed from the stock `scripts/train.sh`
There is no protein pocket, so these must not be passed:
- `--use-src-coord` — no coordinate files exist
- `--dist-attn` — **must be removed.** It builds distance-attention layers, and the
  no-coordinate code path then calls them with the wrong signature. The error is
  `forward() missing 1 required positional argument: 'mask'`, which points nowhere useful.
- `--move-to-origin`, `--random-rotation` — geometric normalisation, meaningless here

## Always check generated validity, never loss alone

```bash
.venv/bin/python pipeline/sanity_check.py --ckpt molonly/ckpt/checkpoint_best.pt --data molonly/bin
```

Run it before and after every training run. A TamGen run can train happily, report a
falling validation loss, and generate 0% valid molecules — that is exactly what happened
to our first molecule-only run. Validation perplexity improved every epoch
(3.94 → 3.80 → 3.67) while the model was emitting carbon chains, because perplexity is
measured with the correct answer fed in one token at a time.

`sanity_check.py` fails loudly on the signatures: low validity, length pinned at the cap,
output collapsed to one repeated motif.

## Stage 2: pocket conditioning

See `pipeline/RECEPTOR_FORMAT.md` for the input spec and ENGINEERING_NOTES.md for the findings.

Helpers for defining pockets that have no ligand sitting in them:

| Script | Use |
| --- | --- |
| `pocket_center.py` | centre from a bound ligand, or from named residues |
| `map_pocket.py` | carry a known pocket onto a homologous chain by sequence alignment |
| `tmd_pocket.py` | locate the pocket inside a 7TM bundle from geometry |
| `compare_pockets.py` | test whether the pocket actually changed the output |

```bash
# molecule-only, but in the pocket-conditioned architecture (1-residue dummy pocket)
.venv/bin/python pipeline/prepare_molonly_pocket.py -o molonly_pocket --max-n 25000
DATA=molonly_pocket/bin bash pipeline/train_protein.sh --fp16

# a real receptor: structures + pocket centres + binder SMILES
.venv/bin/python pipeline/pocket_center.py receptor/structures/x.cif --ligand ABC --csv
.venv/bin/python pipeline/prepare_receptor.py receptor/pairs.csv -o receptor \
    --pdb-path receptor/structures --threshold 10
DATA=receptor/bin bash pipeline/train_protein.sh --fp16
CKPT=receptor/ckpt/checkpoint_best.pt bash pipeline/generate_protein.sh
```

Both default to initialising from `checkpoints/crossdock_pdb_A10/checkpoint_best.pt`,
**not** from `gpt_model/`. That is deliberate — see the warning above.

## What's verified
- data prep: column sniffing, header detection, RDKit validation, InChIKey dedup, salt removal
- binarize: 0.0% unknown tokens
- pocket extraction: reproduces upstream's own published centre for 7vh8 to four decimals
- pocket conditioning: coordinates reach the decoder (moving the pocket 25 Å shifts the
  logits by 5.9), training runs, generation is pocket-specific
- generate: runs, writes output
- evaluate: validity / uniqueness / novelty / internal diversity / NP score, and it
  survives a run that produces zero valid molecules

## Known trap: do not initialise from `gpt_model/` with the default flags

The pretrained GPT was trained with a different decoder architecture than `train.sh`
builds — pre-norm vs post-norm, gelu vs relu, positional embeddings on vs off. Every
parameter name matches, so loading succeeds silently and the weights land in the wrong
network. Measured at step 0, with no training at all: **0% valid**. Matching the
architecture gives **100%**.

Either start from the released protein checkpoint (recommended, see Stage 2), or pass
`GPT_ARCH=1` to `train.sh`. Full detail in ENGINEERING_NOTES.md.
