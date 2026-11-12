# Flavor Generation Model

A molecule generator for flavour discovery, built on [TamGen](https://github.com/microsoft/TamGen),
Microsoft's target-aware molecule generation model.

The model writes new molecules as text (SMILES), and can be conditioned on a protein
binding pocket so that what it writes is shaped for that pocket.

> **What this does and does not tell you.** The model proposes candidate molecules. It
> does not predict binding, and it does not predict taste. A molecule that binds a
> receptor may activate it, do nothing, or block it — inhibitors bind too. Confirming
> that a generated molecule binds, and that it is sweet, needs separate steps
> (docking, a receptor activation assay, and ultimately sensory testing).

## Where to start

| | |
|---|---|
| [`pipeline/README.md`](pipeline/README.md) | how to run everything, step by step |
| [`pipeline/RECEPTOR_FORMAT.md`](pipeline/RECEPTOR_FORMAT.md) | what a receptor needs to look like as input |
| [`ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md) | findings, measurements and known traps |
| [`README.TamGen.md`](README.TamGen.md) | the original upstream TamGen README |

## The two modes

**Molecule-only.** Fine-tune the molecule writer on a set of SMILES, with no protein.
Used to give output a natural-product character.

**Pocket-conditioned.** Supply a receptor structure and a pocket centre, and generate
molecules shaped for that pocket. Multiple pockets are supported and need no code change
or training: each row of the input CSV is an independent (pocket, ligand) pair, and the
pocket measurably changes what is generated. `receptor/pairs.sweet_receptor.csv` defines
five sweet-receptor pockets across three structures; see *Generating for several pockets
at once* in [`pipeline/RECEPTOR_FORMAT.md`](pipeline/RECEPTOR_FORMAT.md) for the evidence
and for how to measure this correctly — the obvious test, counting molecules two pockets
share, gives a misleading answer.

## Quick start

```bash
bash pipeline/setup_env.sh      # build the environment (Python 3.9)
```

Then download `checkpoints.zip` from <https://doi.org/10.5281/zenodo.13751391> and unzip
it into the repo root. **The model weights are not in this repository** — they are
~1.3 GB. Nothing will run without them.

To generate against a receptor, see *Running it end to end* in
[`pipeline/RECEPTOR_FORMAT.md`](pipeline/RECEPTOR_FORMAT.md). No training step is needed:
the released checkpoint already reads pockets.

## Always check generated validity, never loss alone

```bash
.venv/bin/python pipeline/sanity_check.py --ckpt <checkpoint> --data <data> [--coord]
```

A run can train happily, report falling validation loss, and still generate no usable
molecules. That has happened here. Validation loss is measured with the correct answer
fed in one token at a time, so it cannot see a model that falls apart writing unaided.
