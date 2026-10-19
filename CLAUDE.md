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
