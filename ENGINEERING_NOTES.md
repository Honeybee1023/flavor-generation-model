# TamGen — Molecule-Only Pipeline

## What this project is

This repo adapts [TamGen](https://github.com/microsoft/TamGen), a drug-design model
from Microsoft, to generate novel natural-product-like molecules without a protein
target. TamGen was designed for structure-based drug design (molecule + protein pocket);
we use only its pretrained molecule writer.

**The central fact about TamGen:** it is two pieces, not one.
1. A *molecule writer* — a transformer decoder trained on millions of molecules that
   generates new ones token by token.
2. A *protein reader* — an encoder that reads a protein pocket and feeds structural
   hints to the writer.

Measured from the checkpoint: **111.4 million parameters total — 105.5M in
the molecule writer, 7.4M in the protein reader (94% vs 6%).**

This project has no protein. The protein reader receives a placeholder input, and
what we are really using is TamGen's pretrained molecule writer.

## Molecule-only training: what changed

### No code changes needed — just remove flags
One line in `fairseq/tasks/molecule/translation_coord.py`:
`load_coord=self.args.use_src_coord`. Drop `--use-src-coord` and no coordinate files
are ever opened. The dataset class guards every coordinate access with `is not None`.
The authors anticipated this path.

### Flags that MUST be removed when there's no protein
- `--use-src-coord` — no coordinate files exist
- `--dist-attn` — **must be removed.** It builds distance-attention layers, and the
  no-coordinate code path calls them with the wrong signature. The error is
  `forward() missing 1 required positional argument: 'mask'`, which points nowhere
  near the real cause.
- `--move-to-origin`, `--random-rotation` — geometric normalisation, meaningless here

### Two fixes applied to the vendored fairseq (see pipeline/setup_env.sh)
1. **Unused dependency removed.** `fairseq/modules/__init__.py` imported
   `PointTransformer*` classes requiring `torch_geometric` plus five companion packages.
   TamGen never uses them. Removing two import lines eliminates the dependency entirely.
2. **`hasattr` → `getattr`** in `fairseq/models/tgt2drug/transformer_3d.py` — the
   checkpoint-loading code checked whether a setting was *provided* rather than whether
   it *has a value*, causing a confusing error about a missing `seek` method.

### The pretrained writer loads independently of the protein side
Verified by building a synthetic checkpoint over a deliberately reversed vocabulary and
running it through the real loading function: all 958 entries landed correctly.
The loader matches by chemical symbol, not by position, and only touches parameters
whose names begin with `decoder`.

## Getting the checkpoints

Download from **https://doi.org/10.5281/zenodo.13751391**:
- `gpt_model.zip` → unzip into repo root → `gpt_model/checkpoint_best.pt` (the pretrained writer)
- `checkpoints.zip` → unzip into repo root → `checkpoints/` (protein-aware models, for baseline comparison)

## Environment

Python **3.9** (not 3.12/3.13 — the vendored fairseq won't survive them).
PyTorch 2.3.0, RDKit 2024.03.1, NumPy 1.26.4.
CPU is fine for setup, data prep, and small runs; GPU recommended for full training.

## Data format

Two aligned plain-text files per split (`train`, `valid`, `test`), one line per molecule:
- `<split>.m1` — the molecule as space-separated chemical tokens
- `<split>.tg` — the letter `A` on every line (placeholder for the absent protein)

`pipeline/prepare_data.py` handles validation, canonicalization, deduplication,
subsampling, splitting, and tokenization from a raw SMILES file.

## How to run

See `pipeline/README.md` for full details.

```bash
bash pipeline/setup_env.sh                                    # once
.venv/bin/python pipeline/prepare_data.py INPUT.smi -o molonly --max-n 25000
.venv/bin/python preprocess.py -s tg -t m1 --workers 4 \
  --trainpref molonly/src/train --validpref molonly/src/valid --testpref molonly/src/test \
  --destdir molonly/bin --srcdict dict/dict.tg.txt --tgtdict dict/dict.m1.txt
EPOCHS=10 bash pipeline/train.sh --fp16                       # --cpu if no GPU
BEAM=20 bash pipeline/generate.sh
.venv/bin/python pipeline/evaluate.py molonly/gen.log \
  --train molonly/train_smiles.txt -o molonly/results
```

## Evaluation metrics

`pipeline/evaluate.py` reports validity, uniqueness, novelty, internal diversity,
and Natural Product Score, and writes CSVs for downstream analysis.

**Note on NP Score:** it rewards structural features typical of natural products.
Training on natural products and then measuring NP Score produces a self-fulfilling
result. Always report validity, uniqueness, and novelty alongside it.

---

# Stage 2: protein-pocket conditioning

Added 2026-11-02. The plan is molecule-only fine-tuning first, then fine-tune that
checkpoint on receptor-ligand data to add pocket conditioning.

## The released checkpoints are the specification

`checkpoints/crossdock_pdb_A10/checkpoint_best.pt` stores the exact args it was
trained with. Read them rather than guessing at flags:

```bash
.venv/bin/python -c "import torch;print(vars(torch.load('checkpoints/crossdock_pdb_A10/checkpoint_best.pt',map_location='cpu',weights_only=False)['args']))"
```

The protein-conditioned recipe is: `--use-src-coord --dist-attn --move-to-origin
--random-rotation --vae --vae-beta 0.1 --coord-mode raw --dist-decay 3000`, with the
same layer sizes as the molecule-only run. `--mlp-layers` defaults to 0, which matches.

## Can the molecule-only decoder be reused? Yes, mechanically

Verified by direct comparison of the two checkpoints:

- The **decoder is identical in structure**: 242 tensors, same names, same shapes.
- Our molecule-only checkpoint is **missing 20 encoder tensors** a protein run needs
  (`embed_coords`, `vae_encoder.src_pos_embed`, and 16 `distance_attention` tensors).
- It **has 16 tensors a protein run does not want**: `main_encoder.layers.*.self_attn.*`.
  `--dist-attn` swaps `TransformerEncoderLayer` for `DistanceTransformerLayer`, so
  self-attention and distance-attention are mutually exclusive, not additive.

So it cannot be loaded directly — `load_state_dict` is strict and fails at both ends.
`pipeline/merge_checkpoint.py` grafts our decoder onto the released encoder instead,
and verifies the result by rebuilding the real model and loading `strict=True`.

That answers the "can it be transplanted" question mechanically, but it is **not the
path we recommend** — see "The fix" below. Initialising from the released protein
checkpoint removes the need for a graft at all.

Do **not** pass `--pretrained-gpt-checkpoint` to a protein run seeded this way: it
overwrites the decoder with the generic molecule GPT and re-initialises every
cross-attention block.

## Can it be reused usefully? Not yet

Measured on three real pockets, 20 beams each, same data and settings:

| decoder source | valid | unique | median length |
|---|---|---|---|
| released protein checkpoint | 95.0% | 52/60 | 48 |
| our molecule-only fine-tune | 3.3% | 1/60 | 512 (hits the cap) |

The released model works fine on data built by `pipeline/prepare_receptor.py`, so the
data path is sound. The graft is degenerate because **our molecule-only checkpoint is
degenerate** — its own evaluation reports 5.1% validity (`molonly/results/summary.csv`).
Pocket conditioning is not the blocker; the molecule-only stage is.

Note the molecule-only run completed **3 epochs, not 10** — `molonly/ckpt.log` has
three validation lines and loss was still falling (3.94 -> 3.80 -> 3.67).

## Local fixes applied

- **FIX 3** in `fairseq/models/tgt2drug/transformer_3d.py`: `--fix-decoder-params` was
  nested inside the `--pretrained-gpt-checkpoint` branch and ran before the
  cross-attention rebuild, so it was a silent no-op for any run restoring from a
  checkpoint. Moved out and after the rebuild. Verified: trainable decoder drops
  104M -> 18.9M. It also freezes the shared target embedding, so the encoder's
  trainable count falls by 0.74M as well.
- `scipy` added to `pipeline/setup_env.sh`. The pocket-extraction path needs it and
  the `[chem]` extra does not include it.

## New scripts

| script | does |
|---|---|
| `pipeline/merge_checkpoint.py` | grafts our decoder onto the released protein encoder (ablation only — not the recommended path) |
| `pipeline/prepare_receptor.py` | structures + centres + SMILES -> binarized train/valid/test |
| `pipeline/pocket_center.py` | pocket centre from a bound ligand or named residues |
| `pipeline/train_protein.sh` | pocket-conditioned fine-tuning |
| `pipeline/generate_protein.sh` | pocket-conditioned generation |

`pipeline/RECEPTOR_FORMAT.md` is the input spec for whoever prepares receptor data.

**TamGen never reads ligand 3D coordinates.** `use_tgt_coord=False` in the released
model and no dataset ever populates `tgt_coord`. Ligands enter as SMILES only, so
docking and conformer generation are not needed to feed the model.

## Where the molecule-only damage sits

Ablation on the same three pockets, 20 beams each. Cross-attention is "silenced" by
zeroing `encoder_attn.out_proj`, so the pocket contributes exactly zero.

| model | cross-attn | valid | unique | reading |
|---|---|---|---|---|
| released | live | 95.0% | 52/60 | good chemistry, pocket-specific |
| released | silenced | 100.0% | 20/60 | chemistry fine, pocket-specificity gone |
| ours | live | 3.3% | 1/60 | broken |
| ours | silenced | 0.0% | 0/60 | still broken |

The released model's control row is what makes this readable: silencing cross-attention
leaves chemistry intact (100% valid) and removes pocket-specificity (one set of 20
molecules repeated for all three pockets). So cross-attention is exactly the channel the
pocket speaks through, and the ablation is sound.

Since silencing it does **not** rescue our model, the damage is in the decoder body —
self-attention, FFN, embeddings — not in the cross-attention contribution. **Our
molecule-only decoder cannot be fixed at inference time; it has to be retrained.**

Also ruled out:

- `--sample-beta` 1.0 / 0.5 / 0.1 -> 3.3% / 3.3% / 5.0% valid. Latent noise is not it.
- `--sampling --sampling-topp 0.95` stops the length runaway (median 512 -> 79) but
  validity goes to 0% and output is visibly malformed (`=O)=O=O(=O)`, unbalanced rings).
  Beam search was masking the problem, not causing it.

## Root cause: the GPT is loaded into the wrong decoder architecture

Found by generating from an **untrained** model — the GPT loaded, zero training steps:

| step-0 model | valid |
|---|---|
| built the way `pipeline/train.sh` built it | **0.0%** |
| built to match the GPT's own architecture | **100.0%** |

The model is already broken before the first gradient step, so training never had a
chance. Three decoder settings disagree between the GPT and the recipe we inherited:

| setting | gpt_model | crossdock_pdb_A10 | our train.sh |
|---|---|---|---|
| `decoder_normalize_before` | **True** | False | False |
| `activation_fn` | **gelu** | relu | relu |
| `no_token_positional_embeddings` | **False** | True | True |

Pre-norm vs post-norm changes where LayerNorm sits in the residual stream, and the GPT
also shipped sinusoidal positional embeddings that we switch off. The parameter *names*
all match, so `load_state_dict` succeeds without complaint and the weights land in a
network that computes something different from the one they were trained in.

Note the released TamGen checkpoint has the **same** mismatch against the GPT. Upstream
gets away with it by training on far more data for far longer; it recovers. Our 3 CPU
epochs on 22.5k molecules are nowhere near enough.

Earlier hypotheses, now disproven — recorded so nobody re-runs them:

- *Random cross-attention noise is the problem.* No. Zeroing cross-attention leaves the
  step-0 model at 0% valid. (It does explain nothing, but it is also not harmless: see
  the ablation above.)
- *Beam search is the trap.* No, it was masking the problem.
- *The VAE noise dial needs tuning.* No.

## The fix: stop initialising from the GPT

Start from the released protein checkpoint instead. It is already valid, already has a
trained pocket encoder and cross-attention, and its architecture is the one we need for
pocket conditioning — so the whole graft step disappears and plain `--restore-file` works.

```bash
python pipeline/prepare_molonly_pocket.py -o molonly_pocket       # 1-residue dummy pocket
DATA=molonly_pocket/bin INIT=checkpoints/crossdock_pdb_A10/checkpoint_best.pt \
  bash pipeline/train_protein.sh --fp16
```

If you genuinely want a GPT-initialised molecule-only model, `GPT_ARCH=1 bash
pipeline/train.sh` matches the GPT's architecture and starts at 100% valid — but that
checkpoint can never be grafted onto the released pocket encoder.

## Check generated validity, never loss alone

`pipeline/sanity_check.py` samples a checkpoint and fails loudly on the signatures of
this failure: low validity, length pinned at the cap, output collapsed to one motif.

```bash
python pipeline/sanity_check.py --ckpt <ckpt> --data <bin> [--coord]
```

Run it before and after every training run. Validation perplexity improved steadily
(3.94 -> 3.80 -> 3.67) across the run that produced the broken model, because it is
measured with the correct answer fed in one token at a time. It cannot see this.
