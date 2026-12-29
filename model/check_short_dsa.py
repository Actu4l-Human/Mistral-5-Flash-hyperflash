"""Compare fused TP2 DSA gate and pack against separate launches. CPU interpreter unless --cuda."""
import argparse
import os
from pathlib import Path
import sys


TOPK = 2048


def check_batch(torch, dcp, mtp, context, rows):
    shards = context.shards
    device = shards.index.device
    gate = torch.empty(1, device=device, dtype=torch.int32)
    if not context.fuse_score_gate('decode', rows, gate):
        raise ValueError(f'missed {rows}-row gated TP2 decode')
    positions = torch.empty(rows, device=device, dtype=torch.int64)
    lengths = torch.empty(rows, device=device, dtype=torch.int32)
    # An all-fit carry can arrive page 1 first. Keep holes, ties and non-prefix padding.
    data = torch.full((rows, TOPK + 4), -1, device=device, dtype=torch.int32)
    indices = data[:, :TOPK]
    indices[:, :8] = torch.tensor([64, 65, -1, 67, 0, 1, 2, 3], device=device)
    indices[:, 8:68] = torch.arange(4, 64, device=device)
    indices[:, 68] = TOPK
    scores = torch.ones((rows, TOPK), device=device)
    scores[:, 5] = float('nan')
    scores[:, 7] = -0.25
    storage = torch.full_like(data, -99, dtype=torch.float32)
    packed = storage[:, :TOPK]
    original = data.clone()
    reference = torch.empty_like(packed)
    separate_gate = torch.empty_like(gate)
    arguments = indices, scores, lengths, packed
    prepared = {}
    if device.type == 'cuda':
        compiled, options = dcp.prepare_pack_scores(*arguments, gate=gate, gate_positions=positions)
        prepared = dict(compiled=compiled, options=options)
    tables = torch.arange(17, device=device, dtype=torch.int32).flip(0).repeat(rows, 1)
    tables[:, 2] = -1
    for first, last in ((135, TOPK - 1), (135, TOPK), (TOPK, 135), (-1, 135),
                        (TOPK - 1, TOPK), (-1, -1)):
        positions.fill_(-1)
        positions[0], positions[-1] = first, last
        # A missing current page disables cache writes but does not erase a live MTP position.
        tables[-1, 16] = -1 if first == TOPK - 1 else 0
        meta = mtp.MTPMetadata.for_decode_batch(positions, tables, shards=shards)
        lengths.copy_(meta.cache_lengths)
        live = positions.cpu().tolist()
        expected_slots = []
        for row, pos in enumerate(live):
            page = int(tables[row, pos // 128]) if pos >= 0 else -1
            expected_slots.append(page * 64 + pos // 2 % 64 if page >= 0 and pos % 2 == shards.rank else -1)
        if meta.slot_mapping.tolist() != expected_slots:
            raise ValueError(f'incorrect TP2 cache ownership at {live}')
        need = int(max(live) >= TOPK)
        gate.fill_(1 - need)
        storage.fill_(-99)
        reference.fill_(-99)
        dcp.compute_merge_gate(meta.positions, separate_gate, topk=TOPK)
        dcp.pack_scores(indices, scores, lengths, reference, gate=separate_gate)
        dcp.pack_scores(*arguments, gate=gate, gate_positions=positions, **prepared)
        if gate.item() != need or separate_gate.item() != need:
            raise ValueError(f'incorrect gate at {live}')
        if need:
            valid = (indices >= 0) & (indices < lengths[:, None]) & ~scores.isnan()
            expected = torch.where(valid, scores, -torch.inf)
            torch.testing.assert_close(packed, expected, rtol=0, atol=0)
        else:
            if not (packed == -99).all():
                raise ValueError('short rows wrote scores')
            gathered = torch.full((rows, 2 * TOPK), float('nan'), device=device)
            dcp.merge_owned_topk(gathered, indices, lengths, indices, shards, gate=gate)
        torch.testing.assert_close(packed, reference, rtol=0, atol=0)
        torch.testing.assert_close(data, original)
        if not (storage[:, TOPK:] == -99).all():
            raise ValueError('pack crossed a strided row boundary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true', help='exercise prepared launches on an idle GPU')
    args = parser.parse_args()
    recipes = args.recipes.resolve(strict=True)
    sys.path[:0] = [str(args.engine.resolve(strict=True)), str(recipes)]
    if not args.cuda:
        os.environ['TRITON_INTERPRET'] = '1'
    import torch
    import triton
    from hyperflare_recipes.recipes.mistral5 import dcp, mtp

    if not all(Path(module.__file__).resolve().is_relative_to(recipes) for module in (dcp, mtp)):
        raise ValueError('loaded a different recipe checkout')
    if args.cuda and triton.knobs.runtime.interpret:
        raise ValueError('unset TRITON_INTERPRET for --cuda')
    device = 'cuda' if args.cuda else 'cpu'
    gate = torch.empty(1, dtype=torch.int32, device=device)
    other = dcp.ContextParallel(dcp.ContextShards.on(0, 4, device), heads=None, candidates=None, coordinator=None)
    if other.fuse_score_gate('decode', 2, gate):
        raise ValueError('selected TP2 fusion for four ranks')
    for rank in range(2):
        shards = dcp.ContextShards.on(rank, 2, device)
        context = dcp.ContextParallel(shards, heads=None, candidates=None, coordinator=None, remote=True)
        for rows in (1, 2, 8, 32):
            check_batch(torch, dcp, mtp, context, rows)
        if (context.fuse_score_gate('decode', 33, gate) or context.fuse_score_gate('prefill', 2, gate)
                or context.fuse_score_gate('decode', dcp.SLICE_ROWS + 1, gate)
                or context.fuse_score_gate('decode', 2, None)):
            raise ValueError('ineligible gate fusion')
    print(f'{device}: TP2 gate reuse, exact candidate order, mixed lengths, MTP holes and padding passed')
    if not args.cuda:
        print('Interpreter only. Prepared GPU launches, collectives and model execution not tested.')


if __name__ == '__main__':
    main()
