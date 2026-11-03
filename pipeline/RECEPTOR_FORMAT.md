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
the model consumes. Worth keeping that distinction explicit when we report out.

## What is actually needed, per training example

| # | Item | Form | Who |
|---|------|------|-----|
| 1 | Receptor structure | one **mmCIF** file | Honjar / Tiffany |
| 2 | Pocket centre | three numbers, x y z, Angstroms, in that file's own frame | Tiffany |
| 3 | Binder | one SMILES string | Tiffany / Selin |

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
10 Å and 12 Å and compares (`customized_example/build_bindata.sh`); we should too.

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

The second form is the one the sweet receptor will probably need, and it is where
Tiffany's and Selin's literature work lands directly: **a list of binding-site residue
numbers is enough to define the pocket.** No structure of a bound sweetener required.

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

Open question I could not settle here: **whether an experimental human TAS1R2/TAS1R3
structure exists.** The network was unavailable in this session, so the lead mentioning
PDB `9NLB` is unverified. Someone should check RCSB directly before we commit to the
AlphaFold route, because an experimental structure would be materially better and would
also hand us a real pocket centre for free.

## Scale caveat

The released model was trained on tens of thousands of receptor-ligand pairs. We will
have fewer than ten for one receptor. That is enough to *condition* generation on a
pocket, which is what `generate_protein.sh` does with the released weights and no
training at all. It is not enough to *fine-tune* a 111M-parameter model from scratch
without it overfitting hard.

So the realistic plan is: generate against the sweet-receptor pocket using existing
weights first, and treat fine-tuning on a handful of pairs as an experiment that needs
its own careful validation split, not as the default.
