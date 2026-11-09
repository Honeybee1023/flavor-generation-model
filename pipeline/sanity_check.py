#!/usr/bin/env python
"""Generate a small sample from a checkpoint and report whether it is producing chemistry.

Why this exists
---------------
A TamGen run can train happily, report a falling validation loss, and generate 0% valid
molecules. That happened to us: the molecule-only run's validation perplexity improved
every epoch (3.94 -> 3.80 -> 3.67) while the model was in fact emitting carbon chains.
Validation loss is computed with the correct answer fed in one token at a time, so it
cannot see a model that falls apart when it has to write unaided.

Run this before committing to a long run, and after it. It takes a couple of minutes.

    python pipeline/sanity_check.py --ckpt molonly/ckpt/checkpoint_best.pt --data molonly/bin
    python pipeline/sanity_check.py --ckpt receptor/ckpt/checkpoint_best.pt --data receptor/bin --coord

Exit status is 1 if validity falls below --min-valid, so it can gate a pipeline.
"""
import argparse
import re
import subprocess
import sys
import tempfile

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--subset', default='test')
    ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--shards', type=int, default=100,
                    help='process 1/N of the subset, to keep this quick (default %(default)s)')
    ap.add_argument('--coord', action='store_true',
                    help='pass --use-src-coord (needed for pocket-conditioned checkpoints)')
    ap.add_argument('--max-len-b', type=int, default=256)
    ap.add_argument('--min-valid', type=float, default=50.0,
                    help='exit 1 below this %% valid (default %(default)s)')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--placeholder-pocket', action='store_true',
                    help='data uses 1-residue placeholder pockets, so skip the ring check')
    a = ap.parse_args()

    for p in (a.ckpt, a.data):
        if not Path(p).exists():
            sys.exit(f'not found: {p}')

    cmd = [str(REPO / '.venv' / 'bin' / 'python'), str(REPO / 'generate.py'), a.data,
           '-s', 'tg', '-t', 'm1', '--task', 'translation_coord', '--path', a.ckpt,
           '--gen-subset', a.subset, '--beam', str(a.beam), '--nbest', str(a.beam),
           '--max-tokens', '1024', '--max-len-b', str(a.max_len_b), '--seed', '42',
           '--num-shards', str(a.shards), '--shard-id', '0']
    if a.coord:
        cmd.append('--use-src-coord')
    if a.cpu:
        cmd.append('--cpu')

    print(f'sampling from {a.ckpt} (1/{a.shards} of {a.subset}, beam {a.beam})...')
    with tempfile.NamedTemporaryFile('w+', suffix='.log', delete=False) as tmp:
        rc = subprocess.call(cmd, cwd=REPO, stdout=tmp, stderr=subprocess.DEVNULL)
        log = Path(tmp.name)
    if rc != 0:
        sys.exit(f'generate.py failed (exit {rc}); log kept at {log}')

    raw = []
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('H-'):
            parts = line.split('\t')
            if len(parts) >= 3:
                raw.append(parts[2].replace(' ', ''))
    if not raw:
        sys.exit(f'no molecules generated. Log kept at {log}')

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    canonical, mols = [], []
    for s in raw:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            canonical.append(Chem.MolToSmiles(m))
            mols.append(m)

    n = len(raw)
    validity = 100.0 * len(canonical) / n
    unique = len(set(canonical))
    lengths = sorted(len(s) for s in raw)
    median = lengths[len(lengths) // 2]

    # Runaway repetition ("CCCCCC...") is the signature failure. Measure it as the
    # longest single-letter run per molecule, then take the median across the sample.
    #
    # Calibration against 20,000 real COCONUT molecules: median 6, p90 16, p99 24.
    # Long runs genuinely occur in real chemistry (lipid chains), so a single long run
    # means nothing -- it is the median that separates a healthy model from a collapsed
    # one. Measured: released model 3, our broken checkpoint 11.
    #
    # A per-character dominance ratio was tried first and discarded: the broken
    # checkpoint scored *lower* on it (71%) than a healthy fine-tune (83%), because
    # real SMILES are carbon-dominated anyway. It does not discriminate.
    runs = sorted(longest_run(s) for s in raw)
    median_run = runs[len(runs) // 2]

    # Fraction carrying at least one ring. Measured on this repo:
    #   released checkpoint, real pockets   86.5%
    #   natural-product training data       88.8%
    #   our collapsed checkpoint             2.5%
    # The gap is wide and it shows up in a handful of samples, so it is a cheaper
    # signal than validity. Note a placeholder pocket (prepare_molonly_pocket.py)
    # legitimately scores low -- 15.5% measured -- because a 1-residue pocket at the
    # origin gives the model nothing to shape around. Do not gate on it for those.
    with_ring = sum(1 for m in mols if m.GetRingInfo().NumRings() > 0)
    ring_pct = 100.0 * with_ring / len(mols) if mols else 0.0

    print()
    print(f'  generated        {n}')
    print(f'  valid            {validity:.1f}%')
    print(f'  unique valid     {unique}')
    print(f'  median length    {median}')
    print(f'  median longest run {median_run}   (real molecules: 6)')
    print(f'  with ring        {ring_pct:.1f}%   (healthy on real pockets: ~86%)')
    if canonical:
        print(f'  example          {canonical[0][:70]}')
    print()

    problems, warnings = [], []
    if validity < a.min_valid:
        problems.append(f'validity {validity:.1f}% is below {a.min_valid}%')
    if median >= a.max_len_b:
        problems.append(f'median length {median} is at the cap -- output is running away')
    if unique <= 1 and n > 1:
        problems.append('every sample is the same molecule')
    if ring_pct < 20.0 and not a.placeholder_pocket:
        problems.append(f'only {ring_pct:.1f}% of molecules contain a ring '
                        f'(healthy is ~86%) -- output has collapsed to open chains')
    elif ring_pct < 50.0 and not a.placeholder_pocket:
        warnings.append(f'only {ring_pct:.1f}% of molecules contain a ring, well below '
                        f'the ~86% of a healthy run -- watch it')
    if median_run > 15:
        problems.append(f'median longest run is {median_run} -- collapsed to repetition')
    elif median_run > 9:
        warnings.append(f'median longest run is {median_run}, above the 6 typical of real '
                        f'molecules -- watch it')
    if runs[int(len(runs) * 0.9)] >= a.max_len_b // 2:
        warnings.append(f'a tail of samples runs away (p90 run = {runs[int(len(runs)*0.9)]})')

    for w in warnings:
        print(f'  warning: {w}')
    if problems:
        print('\nFAIL')
        for p in problems:
            print(f'  - {p}')
        print(f'\n  log kept at {log}')
        sys.exit(1)
    print(f'{"" if not warnings else chr(10)}PASS -- this checkpoint is producing chemistry')
    log.unlink(missing_ok=True)


def longest_run(s):
    """Longest run of one repeated letter, ignoring brackets, bonds and digits."""
    from itertools import groupby
    letters = re.sub(r'[^A-Za-z]', '', s)
    return max((len(list(g)) for _, g in groupby(letters)), default=0)


if __name__ == '__main__':
    main()
