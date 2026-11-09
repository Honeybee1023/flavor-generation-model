#!/usr/bin/env python
"""Build a protein-conditioned checkpoint from our molecule-only fine-tune.

STATUS: this is no longer the recommended path. It answers the question "can the
molecule-only decoder be transplanted?" (yes, mechanically) and remains useful as an
ablation, but the molecule-only checkpoint it grafts from is itself broken -- see
ENGINEERING_NOTES.md, "Root cause: the GPT is loaded into the wrong decoder architecture".

The recommended path initialises from the released protein checkpoint instead, whose
architecture already matches, so no graft is needed at all:

    python pipeline/prepare_molonly_pocket.py -o molonly_pocket
    DATA=molonly_pocket/bin bash pipeline/train_protein.sh --fp16

Always run pipeline/sanity_check.py on anything this script produces before training on
it. A graft from a broken decoder inherits the breakage.

The problem this solves
-----------------------
Our molecule-only fine-tune (`molonly/ckpt/checkpoint_best.pt`) was trained with
`--use-src-coord` and `--dist-attn` OFF, so its encoder has no coordinate embedder
and no distance-attention layers. Twenty parameter tensors that a protein-conditioned
model needs simply are not in the file, and sixteen tensors it does have
(`main_encoder.layers.*.self_attn.*`) do not exist in a protein-conditioned model,
because `--dist-attn` swaps `TransformerEncoderLayer` for `DistanceTransformerLayer`.
So the molecule-only checkpoint cannot be handed to a protein-conditioned run directly:
`load_state_dict` is strict and would fail at both ends.

The decoder, though, is identical: 242 tensors, same names, same shapes, verified
against the released checkpoint. So we graft.

What this script does
---------------------
Takes the encoder from a released protein-conditioned checkpoint (which was trained to
read real pockets) and the decoder from our molecule-only fine-tune (which was trained
on natural products), and writes a single checkpoint that a protein-conditioned run can
load with `--restore-file`.

Modes
-----
  graft        (default) encoder + decoder cross-attention from the protein checkpoint,
               rest of the decoder from our fine-tune. Cross-attention is the part that
               reads the pocket; ours was trained against a blank placeholder pocket and
               learned to ignore it, so the protein model's version is the one to keep.
  graft-all    encoder from the protein checkpoint, the ENTIRE decoder from our
               fine-tune, cross-attention included. The ablation against `graft`.
  baseline     everything from the protein checkpoint. A control run, and a way to
               confirm the harness itself is sound before blaming the graft.

Usage
-----
  python pipeline/merge_checkpoint.py \
      --protein checkpoints/crossdock_pdb_A10/checkpoint_best.pt \
      --molonly molonly/ckpt/checkpoint_best.pt \
      -o molonly/ckpt/merged_protein_init.pt --mode graft --verify
"""
import argparse
import sys
from pathlib import Path

import torch

# Parameters the protein-conditioned architecture needs that a molecule-only
# checkpoint never contains. Listed so --verify can report on them by name.
COORD_ONLY_PREFIXES = (
    'encoder.main_encoder.embed_coords',
    'encoder.vae_encoder.src_pos_embed',
)
DIST_ATTN_MARKER = 'distance_attention'
SELF_ATTN_MARKER = 'main_encoder.layers'

# Args present in our molecule-only run but absent from the released checkpoint.
# Without them the current code raises AttributeError on paths the 2024 release
# never exercised.
ARG_BACKFILL = {
    'gen_vae': False,
    'gen_rot': False,
    'gen_coord_noise': False,
    'mlp_layers': 0,
    'remove_prefix_fragment': False,
    'input_target': True,
}


def load(path, label):
    p = Path(path)
    if not p.exists():
        sys.exit(f'{label} checkpoint not found: {p}')
    ck = torch.load(p, map_location='cpu', weights_only=False)
    if 'model' not in ck:
        sys.exit(f'{label} checkpoint has no "model" key: {p}')
    print(f'  loaded {label:8s} {p}  ({len(ck["model"])} tensors)')
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protein', default='checkpoints/crossdock_pdb_A10/checkpoint_best.pt',
                    help='released protein-conditioned checkpoint (source of the encoder)')
    ap.add_argument('--molonly', default='molonly/ckpt/checkpoint_best.pt',
                    help='our molecule-only fine-tune (source of the decoder)')
    ap.add_argument('-o', '--output', required=True)
    ap.add_argument('--mode', choices=['graft', 'graft-all', 'baseline'], default='graft')
    ap.add_argument('--verify', action='store_true',
                    help='rebuild the real model and load the result with strict=True')
    a = ap.parse_args()

    print('Reading checkpoints:')
    prot = load(a.protein, 'protein')
    mol = load(a.molonly, 'molonly')
    sp, sm = prot['model'], mol['model']

    # The graft is only meaningful if the two decoders are structurally identical.
    dec_p = {k for k in sp if k.startswith('decoder')}
    dec_m = {k for k in sm if k.startswith('decoder')}
    if dec_p != dec_m:
        sys.exit(f'decoder key sets differ: {len(dec_p - dec_m)} only in protein, '
                 f'{len(dec_m - dec_p)} only in molonly. Cannot graft.')
    bad = [k for k in dec_p if sp[k].shape != sm[k].shape]
    if bad:
        sys.exit(f'decoder shape mismatch on {len(bad)} tensors, first: {bad[0]} '
                 f'{tuple(sp[bad[0]].shape)} vs {tuple(sm[bad[0]].shape)}. Cannot graft.')
    print(f'\n  decoder structurally identical: {len(dec_p)} tensors, all shapes match')

    # Start from the protein checkpoint: it is the only one with a complete
    # parameter set for the target architecture.
    merged = {k: v.clone() for k, v in sp.items()}
    taken, kept = 0, 0

    if a.mode != 'baseline':
        for k in dec_p:
            is_cross_attn = 'encoder_attn' in k
            if a.mode == 'graft' and is_cross_attn:
                kept += 1          # keep the protein model's pocket-reading cross-attn
                continue
            merged[k] = sm[k].clone()
            taken += 1

    print(f'\nMode: {a.mode}')
    print(f'  decoder tensors from our fine-tune: {taken}')
    print(f'  decoder tensors kept from protein:  {kept + (len(dec_p) if a.mode == "baseline" else 0)}')
    print(f'  encoder tensors kept from protein:  {len([k for k in sp if k.startswith("encoder")])}')

    # Carry the protein checkpoint's args: they describe the architecture we are
    # targeting (use_src_coord=True, dist_attn=True), which is the whole point.
    args = prot['args']
    backfilled = []
    for k, v in ARG_BACKFILL.items():
        if not hasattr(args, k):
            setattr(args, k, v)
            backfilled.append(f'{k}={v}')
    if backfilled:
        print(f'  back-filled missing args: {", ".join(backfilled)}')

    out = {
        'args': args,
        'model': merged,
        # Optimizer state is deliberately dropped. Training must start with
        # --reset-optimizer anyway; carrying 1.3 GB of stale Adam moments that
        # belong to a different parameter set invites silent mismatches.
        'optimizer_history': prot.get('optimizer_history', []),
        # fairseq's _upgrade_state_dict reads extra_state['epoch'] unconditionally
        # and crashes on an empty dict, even though --reset-dataloader means none
        # of this is used. Populate it so the loader has nothing to repair.
        'extra_state': {
            'epoch': 1,
            'batch_offset': 0,
            'train_iterator': {'epoch': 1, 'iterations_in_epoch': 0},
            'val_loss': None,
        },
        'last_optimizer_state': None,
    }

    outp = Path(a.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, outp)
    size_gb = outp.stat().st_size / 1e9
    print(f'\nwrote {outp}  ({size_gb:.2f} GB, {len(merged)} tensors)')

    if a.verify:
        verify(outp, args)

    print('\nNext: pipeline/train_protein.sh uses this with --restore-file. '
          'Remember --reset-optimizer --reset-lr-scheduler --reset-meters --reset-dataloader.')


def verify(ckpt_path, args):
    """Rebuild the real model from these args and load the merged weights strictly."""
    print('\n--- verify: rebuilding the real model and loading strict=True ---')
    import numpy as np
    from fairseq import tasks
    from fairseq.data import Dictionary

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Build the model against the real dictionaries, not the checkpoint's shapes,
    # so a vocabulary drift would show up here rather than at training time.
    class _Task:
        def __init__(self, src, tgt):
            self.source_dictionary, self.target_dictionary = src, tgt

    src_dict = Dictionary.load('dict/dict.tg.txt')
    tgt_dict = Dictionary.load('dict/dict.m1.txt')
    print(f'  dict sizes: tg={len(src_dict)}  m1={len(tgt_dict)}')

    from fairseq.models.tgt2drug.transformer_3d import Transformer3D
    # build_model consults pretrained_gpt_checkpoint; clear it so we test the
    # merged weights alone rather than re-running the GPT symbol loader.
    import copy
    build_args = copy.deepcopy(args)
    build_args.pretrained_gpt_checkpoint = None
    build_args.pretrained_model_checkpoint = None
    model = Transformer3D.build_model(build_args, _Task(src_dict, tgt_dict))

    missing, unexpected = model.load_state_dict(ck['model'], strict=False)
    if missing or unexpected:
        print(f'  MISSING   ({len(missing)}):')
        for k in missing[:12]:
            print(f'    {k}')
        print(f'  UNEXPECTED ({len(unexpected)}):')
        for k in unexpected[:12]:
            print(f'    {k}')
        raise SystemExit('verify FAILED: state dict does not match the rebuilt model')
    print('  state dict matches the rebuilt model exactly (0 missing, 0 unexpected)')

    # A forward pass with a fake pocket proves the coordinate pathway is wired up
    # and that cross-attention actually consumes the encoder output.
    model.eval()
    B, P, L = 2, 17, 9      # batch, pocket residues, molecule tokens
    src_tokens = torch.randint(4, len(src_dict), (B, P))
    src_lengths = torch.full((B,), P, dtype=torch.long)
    src_coord = torch.randn(B, P, 3) * 8.0
    prev_out = torch.randint(4, len(tgt_dict), (B, L))
    with torch.no_grad():
        out = model(src_tokens, src_lengths, prev_out,
                    src_coord=src_coord, tgt_tokens=prev_out)
    logits = out[0][0] if isinstance(out, tuple) else out[0]
    print(f'  forward pass OK: logits {tuple(logits.shape)} '
          f'(expect ({B}, {L}, {len(tgt_dict)}))')
    assert logits.shape == (B, L, len(tgt_dict)), 'unexpected logits shape'

    # Does the pocket actually change the output? If coordinates were being
    # ignored, these two would be identical and the conditioning would be a no-op.
    with torch.no_grad():
        out2 = model(src_tokens, src_lengths, prev_out,
                     src_coord=src_coord + 25.0, tgt_tokens=prev_out)
    logits2 = out2[0][0] if isinstance(out2, tuple) else out2[0]
    delta = (logits - logits2).abs().max().item()
    print(f'  max logit change when the pocket is moved 25 A: {delta:.4f}')
    if delta < 1e-6:
        print('  WARNING: output did not respond to the coordinates at all. '
              'Check --use-src-coord and --move-to-origin.')
    else:
        print('  coordinates reach the output: conditioning pathway is live')
    print('--- verify PASSED ---')


if __name__ == '__main__':
    main()
