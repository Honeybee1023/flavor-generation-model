#!/usr/bin/env python
"""Turn a raw SMILES file into TamGen's molecule-only training format.

Usage:
  python pipeline/prepare_data.py INPUT.smi -o molonly --max-n 25000

Input: any plain-text file with one molecule per line. A second column
(an ID) is detected and ignored automatically. Header line detected too.

Output: molonly/src/{train,valid,test}.{m1,tg}
  .m1 = tokenized SMILES   .tg = 'A' placeholder (no protein pocket)
Then run preprocess.py to binarize (see README).
"""
import argparse, random, sys, csv
from pathlib import Path
from collections import Counter

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fairseq.molecule_utils.basic.smiles_utils import tokenize_smiles


def sniff(path, n=50):
    """Detect delimiter, which column holds SMILES, and whether row 0 is a header."""
    rows = []
    with open(path, errors='replace') as f:
        for i, line in enumerate(f):
            if i >= n: break
            rows.append(line.rstrip('\n'))
    if not rows:
        sys.exit('empty file')
    delim = '\t' if '\t' in rows[0] else (',' if ',' in rows[0] else None)
    parts = [r.split(delim) if delim else [r] for r in rows]
    ncol = Counter(len(p) for p in parts).most_common(1)[0][0]
    # SMILES column = the one that parses most often (skip row 0 in case of header)
    best, best_ok = 0, -1
    probe = [p for p in parts[1:] if len(p) == ncol] or parts
    for c in range(ncol):
        ok = sum(Chem.MolFromSmiles(p[c].strip()) is not None for p in probe)
        if ok > best_ok: best, best_ok = c, ok
    header = Chem.MolFromSmiles(parts[0][best].strip()) is None
    return delim, best, ncol, header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('-o', '--outdir', default='molonly')
    ap.add_argument('--max-n', type=int, default=0, help='subsample to N molecules (0 = keep all)')
    ap.add_argument('--max-len', type=int, default=200, help='drop SMILES longer than this many characters')
    ap.add_argument('--keep-stereo', action='store_true', default=True)
    ap.add_argument('--strip-stereo', dest='keep_stereo', action='store_false')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    delim, col, ncol, header = sniff(a.input)
    print(f"detected: {ncol} column(s), delimiter={delim!r}, SMILES in column {col}, header={header}")

    seen, kept = set(), []
    stats = Counter()
    with open(a.input, errors='replace') as f:
        for i, line in enumerate(f):
            if i == 0 and header: continue
            line = line.rstrip('\n')
            if not line.strip(): continue
            stats['read'] += 1
            parts = line.split(delim) if delim else [line]
            if col >= len(parts): stats['malformed'] += 1; continue
            smi = parts[col].strip()
            if len(smi) > a.max_len: stats['too_long'] += 1; continue
            m = Chem.MolFromSmiles(smi)
            if m is None: stats['unparseable'] += 1; continue
            if '.' in Chem.MolToSmiles(m): stats['salt_or_mixture'] += 1; continue
            if not a.keep_stereo: Chem.RemoveStereochemistry(m)
            try: key = inchi.MolToInchiKey(m)
            except Exception: stats['inchi_failed'] += 1; continue
            if key in seen: stats['duplicate'] += 1; continue
            seen.add(key)
            kept.append(Chem.MolToSmiles(m))
            if stats['read'] % 100000 == 0: print(f"  ...{stats['read']:,} read, {len(kept):,} kept")

    print(f"\nread {stats['read']:,}  ->  kept {len(kept):,} unique valid molecules")
    for k in ('duplicate','unparseable','salt_or_mixture','too_long','malformed','inchi_failed'):
        if stats[k]: print(f"  dropped {stats[k]:,} ({k})")

    random.seed(a.seed); random.shuffle(kept)
    if a.max_n and len(kept) > a.max_n:
        print(f"subsampling {len(kept):,} -> {a.max_n:,}")
        kept = kept[:a.max_n]

    n = len(kept)
    sp = {'train': kept[:int(.9*n)], 'valid': kept[int(.9*n):int(.95*n)], 'test': kept[int(.95*n):]}
    out = Path(a.outdir)/'src'; out.mkdir(parents=True, exist_ok=True)
    for name, items in sp.items():
        with open(out/f'{name}.m1','w') as fm, open(out/f'{name}.tg','w') as ft:
            for s in items:
                fm.write(tokenize_smiles(s)+'\n'); ft.write('A\n')
        print(f"{name}: {len(items):,}")
    # the held-out reference set, for the novelty metric
    (Path(a.outdir)/'train_smiles.txt').write_text('\n'.join(sp['train'])+'\n')
    print(f"\nwrote {out}/  -- next: see pipeline/README.md")

if __name__ == '__main__':
    main()
