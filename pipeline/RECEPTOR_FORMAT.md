# What TamGen needs for a receptor

Written for the sweet-receptor work. Everything here was read out of the code and
checked against the released checkpoint, not inferred from the paper.

---

## The headline: no ligand poses, no docking

**TamGen never sees the ligand in 3D.** The ligand enters the model only as a SMILES
token sequence. The only coordinates it reads are the receptor's.

Evidence:

- The released checkpoint was trained with `use_tgt_coord = False`.
- No dataset in the repo ever populates `tgt_coord`. `LanguagePairCoordinatesDataset`
  collates `src_coord` and nothing else (`fairseq/data/molecule/language_pair_coord_dataset.py`).
  The `tgt_coord` argument threaded through `VAEEncoder.forward` is dead code on every
  path the data pipeline can reach.

So for TamGen we do **not** need docked poses, co-crystal ligand conformers, or RDKit
3D embeddings. Generating them would be real work spent on an input the model discards.

This does not make poses worthless to the project overall. They would matter for
*validating* generated molecules afterwards, which is a separate question from what
the model consumes. Worth keeping that distinction explicit in any write-up.

## What is actually needed, per training example

| # | Item | Form |
|---|------|------|
| 1 | Receptor structure | one **mmCIF** file |
| 2 | Pocket centre | three numbers, x y z, Angstroms, in that file's own frame |
| 3 | Binder | one SMILES string |

That is the whole input. One CSV row per receptor-ligand pair:

```csv
pdb_id,center_x,center_y,center_z,smiles,split
9xyz,-18.764,17.150,-25.144,OC[C@H]1O[C@H](O)...,train
```

- `pdb_id` — a 4-character PDB code, or the **lowercase** stem of a `.cif` file we
  supply ourselves. The code lowercases this before looking for the file, so
  `TAS1R2.cif` will never be found; name it `tas1r2.cif`.
- `split` — optional (`train` / `valid` / `test`). Omitted, rows are split 90/5/5.

Build it with:

```bash
python pipeline/prepare_receptor.py receptor/pairs.csv -o receptor \
    --pdb-path receptor/structures --threshold 10
```

## Structure file requirements

- **mmCIF only.** The parser is AlphaFold2's. `.pdb` files are not read on this path;
  convert first.
- Unknown codes are fetched from RCSB automatically. Our own files go in `--pdb-path`.
- An AlphaFold or homology model works, as long as it is valid mmCIF with real
  coordinates. The model only ever reads one point per residue, so sub-Angstrom
  side-chain accuracy does not matter much; **the fold and the pocket location do.**
- Multi-chain is fine and is handled correctly. Every chain is scanned and residues
  near the centre are concatenated in sorted-chain order. For a TAS1R2/TAS1R3
  heterodimer, a pocket at the interface will correctly draw residues from both.

## How the pocket is defined

One point and a radius, nothing more:

1. Every residue's centre of gravity is computed, across all chains.
2. Residues whose centre falls within `--threshold` Angstroms (default 10) of the
   pocket centre are kept.
3. Kept residues become the input sequence: one-letter amino-acid codes, plus one
   `(x, y, z)` per residue.

So the pocket is a **ball**, not a surface or a cavity. Place the centre carefully:
it is the only thing that decides which residues the model sees. Upstream runs both
10 Å and 12 Å and compares; we should too. Pass `--threshold` to try both.

Typical sizes: on our three test structures, a 10 Å ball gave 26-34 residues. If a
pocket comes back with very few residues, the centre is probably outside the protein.

### Getting the centre

```bash
# ligand bound in the structure: use its centroid
python pipeline/pocket_center.py structures/7vh8.cif --ligand 4WI --csv

# no ligand: average the residues that mutagenesis says line the site
python pipeline/pocket_center.py structures/tas1r2.cif --residues A:147,A:302,A:303 --csv
```

The first form reproduces upstream's own published centre for 7vh8 to four decimals,
so the arithmetic matches what the released model was trained on.

The second form is the one the sweet receptor will probably need, and it is the reason
literature mutagenesis data is sufficient here: **a list of binding-site residue numbers
is enough to define the pocket.** No structure of a bound sweetener required.

## What comes out

```
receptor/src/{train,valid,test}.tg      pocket residues, space-separated 1-letter codes
receptor/src/{train,valid,test}.m1      tokenized ligand SMILES
receptor/src/{split}-coordinates.pkl    {row_index: float32 array (n_residues, 3)}
receptor/src/{split}-info.csv           provenance: pdb_id, centre, pocket size, SMILES
receptor/bin/                           binarized, ready for training
```

Two things to know about the binary form:

- The coordinate file must be named `<split>.tg-m1.tg.coord`. Any other name is
  ignored **silently**: training runs, and the pocket is simply never read.
- Row order in `.tg`, `.m1` and the coordinate pickle must match exactly. They are
  joined by line index, with no key and no check. `-info.csv` records the mapping so a
  mix-up is detectable after the fact.

## Running it end to end

To get molecules for a pocket you do **not** need to train anything. The released
checkpoint already reads pockets and scores ~95% validity, so generation works directly.

One-time setup:

```bash
bash pipeline/setup_env.sh          # builds .venv (Python 3.9)
```

Then download `checkpoints.zip` from <https://doi.org/10.5281/zenodo.13751391> and unzip
it into the repo root, so that this file exists:

```
checkpoints/crossdock_pdb_A10/checkpoint_best.pt
```

**The checkpoint is not in this repo** — it is ~1.3 GB, so it is gitignored. Nothing will
run without it, and the error it produces if it is missing is not obvious.

Put your structure at `receptor/structures/<pdb_id>.cif` (lowercase stem, matching the
`pdb_id` column), then:

```bash
# 1. pairs.csv + structure -> binarized data
.venv/bin/python pipeline/prepare_receptor.py receptor/pairs.csv -o receptor \
    --pdb-path receptor/structures --threshold 10

# 2. generate, straight from the released checkpoint -- no training step
CKPT=checkpoints/crossdock_pdb_A10/checkpoint_best.pt \
DATA=receptor/bin OUT=receptor/gen.log BEAM=20 bash pipeline/generate_protein.sh

# 3. score the output
.venv/bin/python pipeline/evaluate.py receptor/gen.log -o receptor/results
```

If every row of `pairs.csv` is a pocket you want molecules for, give them all
`split=test` so none is held back for training.

Fine-tuning on receptor-ligand pairs (`pipeline/train_protein.sh`) is a separate,
later step, and with only a handful of binders it will change little. Generate first.

## For the sweet receptor specifically

What we need from the structural side, in priority order:

1. **A structure of TAS1R2/TAS1R3.** Experimental if one exists; otherwise AlphaFold
   models of UniProt Q8TE23 (TAS1R2) and Q7RTX0 (TAS1R3). If we use a predicted model,
   we report it as one — a predicted pocket is a real caveat, not a footnote.
2. **A pocket centre.** Either the centroid of a bound sweetener, or the centroid of
   the Venus flytrap binding-site residues from the mutagenesis literature. The second
   route needs only residue numbers.
3. **5-10 binder SMILES** with the evidence tier recorded per compound
   (experimental binding / functional assay / predicted only). SMILES alone — no 3D.

On the structure itself: points 1 and 2 are done. `receptor/pairs.sweet_receptor.csv`
defines five pockets built from three experimental structures, and no AlphaFold fallback
was needed. Point 3, binder SMILES per pocket, is still open and is the only thing
blocking a training run.

### The five pockets, and how each centre was obtained

| Pocket | Structure | Residues | How the centre was found | Evidence |
| --- | --- | --- | --- | --- |
| TAS1R2 VFT, orthosteric | 9NOV chain A | 36 | centroid of the bound sucralose | experimental |
| TAS1R2 VFT, orthosteric | 9UTB chain A | 35 | centroid of the bound sucralose | experimental |
| TAS1R3 VFT, equivalent cleft | 9NOV chain B | 25 | `map_pocket.py`, carried from chain A | predicted |
| TAS1R3 TMD | 9UTB chain B | 42 | `tmd_pocket.py`, bundle geometry | lining matches the literature |
| TAS1R2 TMD | 9UTB chain A | 39 | `tmd_pocket.py`, bundle geometry | predicted |

Chain assignment, which the table above depends on: in both 9NOV and 9UTB, **chain A is
TAS1R2 and chain B is TAS1R3**. This was not taken from the deposition metadata but
confirmed from the coordinates — the sucralose pocket in chain A contains Tyr103, Asp142
and Ser144, the TAS1R2 residues the sweetener literature reports, and the same pocket
appears in both structures independently.

Sucralose is deposited as two linked components rather than one residue (`RRY`, the
dichloro-fructofuranose, and `RRJ`, the chloro-galactopyranose), so `--ligand` on either
one alone gives the centroid of half the molecule, about 2.5 Å off. Select both:

```bash
.venv/bin/python pipeline/pocket_center.py receptor/structures/9nov.cif --residues C:1,C:2 --csv
```

### On residue numbering

The mutagenesis literature numbers residues by UniProt entry and deposited structures use
their own scheme, so transplanting published residue numbers into a pocket centre can
fail silently — you still get a pocket, just not the one you meant. Both tools above
avoid depending on published numbers at all: one works by sequence alignment, the other
from geometry.

That makes the agreement a genuine check rather than an assumption, and in 9UTB it holds.
The TAS1R3 transmembrane pocket found purely from bundle geometry is lined by Gln637,
Ser640, His641, Phe730 and Leu798 — the residues the literature reports for the
lactisole/cyclamate site, at the numbers the literature uses. For this structure the two
numbering schemes coincide. Confirm it again for any new structure rather than assuming.

## Scale caveat

The released model was trained on tens of thousands of receptor-ligand pairs. We will
have fewer than ten for one receptor. That is enough to *condition* generation on a
pocket, which is what `generate_protein.sh` does with the released weights and no
training at all. It is not enough to *fine-tune* a 111M-parameter model from scratch
without it overfitting hard.

So the realistic plan is: generate against the sweet-receptor pocket using existing
weights first, and treat fine-tuning on a handful of pairs as an experiment that needs
its own careful validation split, not as the default.

## Validate every pocket before you run it

A pocket centre is three numbers and wrong numbers do not announce themselves. The pocket
is "every residue within 10 A of this point", so a centre that is off by a few Angstroms
still yields a pocket, and a centre outside the protein yields a tiny one. Generation
proceeds either way and produces molecules. The failure is silent.

```bash
.venv/bin/python pipeline/validate_pockets.py receptor/pairs.sweet_receptor.csv \
    --pdb-path receptor/structures
```

It checks two things and exits 1 on failure, so it can gate a run:

- **size** — 25-45 residues at 10 A. Measured across the pockets in this repo: 25 to 42.
  Far below means the centre has escaped the protein; far above means it is in bulk
  protein rather than a cavity.
- **identity** — the residues the centre actually touches, printed so they can be read
  against what the pocket was supposed to be. Name the ones a source specifies in an
  `expect` column and they are checked automatically.

Fill in `expect` wherever a source names residues. It is the stronger of the two checks,
because it catches what size cannot: **a plausible-sized pocket in the wrong place.** It
also quietly tests whether the source's residue numbering agrees with the structure's.

### What this caught

Twelve pocket centres were supplied for twelve sweet-receptor entries. Ten were correct.
Checking each centre against the ligand actually modelled in its structure shows why:
for every ligand-bound entry the centre sits on the ligand centroid to **0.00 A**, so the
method used to derive them was sound.

The two failures are both **apo** structures, which have no ligand to take a centroid
from, and whose centre had been copied from a related entry that does not share their
coordinate frame:

| Entry | Supplied centre gave | Problem |
| --- | --- | --- |
| `9ut8` | 33 residues, chain A | **Passes on size, wrong site.** Lining is Leu209-Val273, not the sweetener site. Copied from `9utb`. |
| `9uta` | 19 residues, chain B | Too small, and this entry is transmembrane-only — it has no flytrap domain for a flytrap centre to land in. |

`9ut8` is the instructive one: a size-only check would have passed it and the run would
have quietly conditioned on the wrong part of the protein.

Both are corrected in `receptor/pairs.sweet_receptor.csv`. For `9ut8`, the residues lining
the verified `9utb` pocket were re-centred in the apo structure, which moves the centre
11.5 A. For `9uta`, `tmd_pocket.py` found the transmembrane pocket its own geometry
implies. Both corrections now pass the identity check in full.

Two entries are also titled for a ligand that is not in the deposited file (`9now`,
aspartame; `9not`, sucralose) — their centres are fine, but do not expect to read a
ligand out of them.

## The four sites, in one coordinate frame

`receptor/pockets.four_sites.csv` holds the four distinct binding sites of the receptor,
all taken from **9UTB** so that they share one coordinate frame. Anything that compares
sites against each other -- docking especially -- needs that, because centres copied
between entries land in the wrong place (see the two corrections above).

| pocket | chain | centre | residues | basis |
| --- | --- | --- | --- | --- |
| TAS1R2 VFT | A | 179.511 169.180 124.916 | 35 | experimental; sits on the bound ligand to 0.00 A |
| TAS1R3 VFT | B | 189.979 201.283 123.044 | 28 | homology, carried from the TAS1R2 site |
| TAS1R2 TMD | A | 178.562 200.082 216.802 | 39 | geometry of the 7TM bundle |
| TAS1R3 TMD | B | 194.346 177.989 215.180 | 42 | experimental; lactisole site |

All four pass `validate_pockets.py`. The closest two centres are 27 A apart, so at the
10 A pocket radius no two of them share a residue.

**The TAS1R3 VFT centre is the weakest of the four and should be reported as such.** It
was carried onto chain B by aligning the two chains' observed sequences (32.8% identity,
33 of 35 pocket residues mapped), not read off a bound ligand. The TAS1R2 site's TYR103
has no equivalent in TAS1R3 at all -- it falls in an alignment gap -- so the two sites are
genuinely not the same site, and the identity check for this row asserts only the two
residues that do map (HIS145, SER147).

**If several pockets come out at the same centre, suspect indexing by `pdb_id`.** All four
sites here live in one entry, so any dict, merge or duplicate-drop keyed on the PDB ID
alone keeps one row and silently discards the rest. Deriving a centre by auto-detecting a
bound ligand has the same failure: the lookup finds the same ligand every time. Explicit
`center_x/y/z` per row is what avoids both. `prepare_receptor.py` reads rows as a list and
is not affected.

## Generating for several pockets at once

This needs no code change and no training. Every row of `pairs.csv` is an independent
(pocket, ligand) pair, so a file with several pockets produces molecules for each of them
in one run. Pockets may share a structure file — three of the five below come from 9UTB.

```bash
.venv/bin/python pipeline/prepare_receptor.py receptor/pairs.sweet_receptor.csv \
    -o receptor --pdb-path receptor/structures --threshold 10
DATA=receptor/bin CKPT=checkpoints/crossdock_pdb_A10/checkpoint_best.pt \
    OUT=receptor/gen_seed42.log BEAM=40 SEED=42 bash pipeline/generate_protein.sh --cpu
```

Measured on the five sweet-receptor pockets, released weights, no fine-tuning, four seeds
at beam 40 (800 molecules, CPU): **96-99% valid, 94-99% containing a ring** — in the same
band as the released model on its own benchmark pockets, so real TAS1R pockets are not
unusual input.

### Beam search or sampling

`generate_protein.sh` uses beam search by default. Sampling is available by passing
`--sampling --sampling-topp P` through to it. Measured across the five pockets, four
seeds, 40 candidates each (800 molecules per setting, CPU, released weights):

| setting | validity | unique valid | unique/valid | internal diversity | pocket signal |
| --- | --- | --- | --- | --- | --- |
| beam 40 | 98.4% | 624 | 79.3% | 0.826 | **2.65%** |
| top-p 0.80 | 85.4% | **671** | 98.2% | 0.878 | 0.31% |
| top-p 0.90 | 67.1% | 535 | 99.6% | 0.891 | 0.22% |
| top-p 0.95 | 40.5% | 324 | 100.0% | 0.911 | 0.22% |

"Pocket signal" is the separation from the permutation test above, divided by the
within-pocket spread. The raw separation cannot be compared across these rows, because
they differ in how spread out their output is to begin with; the ratio can.

Two things to take from this.

**Validity falls off a cliff above top-p 0.80.** At 0.95 fewer than half the outputs
parse, and the unique-molecule yield is about half beam's despite every valid molecule
being distinct. 0.95 is not a useful setting here.

**top-p 0.80 beats beam on yield and diversity, and loses on pocket conditioning.** It
returns more unique valid molecules than beam does (671 against 624) and they are more
varied (0.878 against 0.826), because beam spends roughly a fifth of its output on
duplicates. But its pocket signal is about eight times weaker.

That is the real trade, and it is not a tuning problem. Beam search concentrates output
where the pocket's effect on the token probabilities dominates; sampling draws from the
tail, which adds variation the pocket had no say in. More diversity and stronger pocket
conditioning pull against each other.

So: **beam 40 stays the default**, because demonstrating that generation responds to the
pocket is the point of conditioning on one at all. Reach for `--sampling --sampling-topp
0.80` when the goal is to cover more chemical space and a weaker pocket signal is an
acceptable price — and say which setting produced a molecule set, because the two are not
interchangeable.

### Measuring whether the pocket mattered

Counting molecules two pockets have in common does **not** answer this, and the number is
actively misleading. Generation draws a few dozen molecules from an enormous space, so
two runs rarely coincide whatever the pocket is:

| comparison | mean overlap |
| --- | --- |
| same pocket, different seed | 9.7% |
| different pockets | 7.6% |

The gap is inside the noise (Welch t = 1.9 over 150 comparisons). An early two-seed run
showed roughly double the overlap for the same pocket and did not survive two more seeds.
**A low overlap between pockets is not evidence of anything** — it is the expected result
of sampling, and a model ignoring the pocket entirely would produce it too.

Comparing distributions does answer it. `pipeline/compare_pockets.py` pools the seeds per
pocket and tests whether molecules generated for the same pocket resemble each other more
than molecules generated for different ones, over Morgan fingerprints, with the null
tested directly by shuffling the pocket labels:

```bash
.venv/bin/python pipeline/compare_pockets.py receptor/src/test-info.csv receptor/gen_seed*.log
```

Measured: separation `+0.0218` against a shuffled null of `+0.0001 ± 0.0006`, **p = 0.005**.
The pocket changes the distribution of what is generated.

The direction is chemically coherent, which is the part worth showing someone. Pooling the
three flytrap pockets against the two transmembrane pockets — polar sugar-binding clefts
versus lipophilic helical bundles — the molecules differ the way the pockets do:

| | flytrap (n=469) | transmembrane (n=318) | p |
| --- | --- | --- | --- |
| logP | 0.77 | 1.10 | 0.006 |
| TPSA | 116.6 | 106.9 | 0.001 |
| H-bond donors | 3.86 | 3.40 | 0.0005 |

More lipophilic, less polar molecules for the more lipophilic, less polar sites. This
agrees with the cross-attention ablation in ENGINEERING_NOTES.md, which reaches the same
conclusion by a different route.

**None of this is evidence that any molecule binds.** It shows generation responds to
pocket geometry. Binding is a docking question and taste is an assay question; see the
caveat in the top-level README.
