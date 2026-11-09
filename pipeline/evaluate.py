#!/usr/bin/env python
"""Score generated molecules. Score generated molecules and produce evaluation CSVs.

Usage: python pipeline/evaluate.py GEN.log --train molonly/train_smiles.txt -o results
Reads fairseq generate.py output (H- lines) or a plain one-SMILES-per-line file.
"""
import argparse, sys, os, csv
from pathlib import Path
from collections import Counter
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, AllChem, RDConfig
RDLogger.DisableLog('rdApp.*')
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer

def load(path):
    out = []
    for line in open(path, errors='replace'):
        if line.startswith('H-'):
            p = line.rstrip('\n').split('\t')
            if len(p) >= 3: out.append(p[2].replace(' ', ''))
        elif not line.startswith(('S-','T-','P-','D-','|')) and line.strip():
            out.append(line.strip())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('generated')
    ap.add_argument('--train', help='training SMILES, for the novelty metric')
    ap.add_argument('-o', '--outdir', default='results')
    a = ap.parse_args()

    raw = load(a.generated)
    if not raw: sys.exit('no molecules found in input')
    fscore = npscorer.readNPModel()

    valid, canon = [], []
    for s in raw:
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        valid.append(m); canon.append(Chem.MolToSmiles(m))

    uniq = sorted(set(canon))
    train = set()
    if a.train and Path(a.train).exists():
        for l in open(a.train):
            m = Chem.MolFromSmiles(l.strip())
            if m: train.add(Chem.MolToSmiles(m))
    novel = [s for s in uniq if s not in train] if train else []

    rows = []
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        rows.append(dict(smiles=s, np_score=round(npscorer.scoreMol(m, fscore), 3),
                         mw=round(Descriptors.MolWt(m), 1), logp=round(Descriptors.MolLogP(m), 2),
                         rings=m.GetRingInfo().NumRings(), heavy_atoms=m.GetNumHeavyAtoms(),
                         novel=(s not in train) if train else ''))

    # internal diversity = 1 - mean pairwise Tanimoto similarity
    div = ''
    if len(uniq) > 1:
        fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in uniq[:1000]]
        tot = cnt = 0
        for i in range(len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:])
            tot += sum(sims); cnt += len(sims)
        div = round(1 - tot/cnt, 3) if cnt else ''

    nps = [r['np_score'] for r in rows]
    # Fraction carrying at least one ring. Natural-product training sets run ~89%;
    # a collapsed model emits open chains, so this falls to single digits. It moves
    # earlier and more legibly than validity, so it is worth reporting next to it.
    with_ring = sum(1 for r in rows if r['rings'] > 0)
    summary = {
        'generated': len(raw),
        'valid': len(valid),
        'validity_pct': round(100*len(valid)/len(raw), 1),
        'unique_valid': len(uniq),
        # molecules.csv has ONE ROW PER UNIQUE VALID MOLECULE, not per generated or
        # per valid one. Stated explicitly because comparing the row count against
        # 'generated' or 'valid' looks like data loss and is not.
        'molecules_csv_rows': len(rows),
        'with_ring_pct': round(100*with_ring/len(rows), 1) if rows else '',
        'uniqueness_pct': round(100*len(uniq)/len(valid), 1) if valid else 0,
        'novel_vs_train': len(novel) if train else 'n/a (no --train given)',
        'novelty_pct': round(100*len(novel)/len(uniq), 1) if train and uniq else 'n/a',
        'internal_diversity': div,
        'np_score_mean': round(sum(nps)/len(nps), 3) if nps else '',
        'np_score_min': min(nps) if nps else '', 'np_score_max': max(nps) if nps else '',
    }
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    cols = ['smiles','np_score','mw','logp','rings','heavy_atoms','novel']
    with open(out/'molecules.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    with open(out/'summary.csv','w',newline='') as f:
        w = csv.writer(f); w.writerow(['metric','value'])
        for k,v in summary.items(): w.writerow([k,v])
    print("\n=== summary ===")
    for k,v in summary.items(): print(f"{k:22s} {v}")
    print(f"\nwrote {out}/molecules.csv ({len(rows)} rows = unique valid molecules, "
          f"deduplicated from {len(valid)} valid of {len(raw)} generated)")
    print(f"wrote {out}/summary.csv")
    print("\nNOTE: NP score measures structural resemblance to natural products, not flavour.")

if __name__ == '__main__':
    main()
