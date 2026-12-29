"""Check the ordered Mistral DCP kernels on one idle GPU or interpret short merges on CPU."""
import argparse
from pathlib import Path
import sys

import torch
import triton

TOPK = 2048


def check_short(dcp, shards):
    rotated = [64, 65, 66, 67, *range(64)]
    rows = [rotated, [4, -1, 0, 2], [], [0], [2, 1, 2, 0], list(range(67)),
            list(range(1023, -1, -1)), list(range(TOPK - 1, -1, -1))]
    data = torch.full((len(rows), TOPK + 7), -1, dtype=torch.int32)
    expected = data.clone()
    for i, row in enumerate(rows):
        data[i, :len(row)] = torch.tensor(row, dtype=torch.int32)
        valid = sorted(x for x in row if x != -1)
        expected[i, :len(valid)] = torch.tensor(valid, dtype=torch.int32)
    data[:, TOPK:] = expected[:, TOPK:] = -99
    device = shards.index.device
    lens = torch.tensor([68, 6, 0, 1, 3, 67, 1024, TOPK], dtype=torch.int32, device=device)
    gate = torch.empty(1, dtype=torch.int32, device=device)
    dcp.compute_merge_gate(torch.tensor([TOPK - 1, -1], device=device), gate, topk=TOPK)
    if gate.item() != 0:
        raise ValueError('a short batch requested a global merge')
    scores = torch.full((len(rows), shards.world * TOPK), float('nan'), device=device)
    for ordered in (False, True):
        source = data.to(device, copy=True)
        own = source[:, :TOPK]
        separate = torch.full((len(rows), TOPK + 3), -99, dtype=torch.int32, device=device)
        out = separate[:, :TOPK]
        out.copy_(own)
        dcp.merge_owned_topk(scores, own, lens, out, shards, gate=gate, order_short=ordered)
        want = expected if ordered else data
        torch.testing.assert_close(out.cpu(), want[:, :TOPK])
        torch.testing.assert_close(source.cpu(), data)
        if not (separate[:, TOPK:] == -99).all():
            raise ValueError('out-of-place merge crossed a row boundary')
        if own.is_cuda:
            compiled, options = dcp.prepare_merge_owned_topk(scores, own, lens, own, shards,
                                                            gate=gate, order_short=ordered)
            dcp.merge_owned_topk(scores, own, lens, own, shards, gate=gate, order_short=ordered,
                                 compiled=compiled, options=options)
        else:
            dcp.merge_owned_topk(scores, own, lens, own, shards, gate=gate, order_short=ordered)
        torch.testing.assert_close(source.cpu(), want)


def check_decode_reuse(dcp, shards):
    device = shards.index.device
    gate = torch.empty(1, dtype=torch.int32, device=device)
    positions = torch.empty(2, dtype=torch.int64, device=device)
    scores = torch.full((2, shards.world * TOPK), float('nan'), device=device)
    own = torch.empty((2, TOPK), dtype=torch.int32, device=device)
    lengths = torch.empty(2, dtype=torch.int32, device=device)
    args = scores, own, lengths, own, shards
    gate_args = {}
    merge_args = {}
    if own.is_cuda:
        compiled, options = dcp.prepare_compute_merge_gate(positions, gate, topk=TOPK)
        gate_args = dict(compiled=compiled, options=options)
        compiled, options = dcp.prepare_merge_owned_topk(*args, gate=gate, order_short=True)
        merge_args = dict(compiled=compiled, options=options)

    for pair in ((127, TOPK), (TOPK - 1, -1), (128, 254), (129, 255), (-1, 256)):
        positions.copy_(torch.tensor(pair))
        dcp.compute_merge_gate(positions, gate, topk=TOPK, **gate_args)
        if gate.item() != int(max(pair) >= TOPK):
            raise ValueError(f'stale merge gate at {pair}')
        if max(pair) >= TOPK:
            continue
        expected = torch.full((2, TOPK), -1, dtype=torch.int32)
        for row, pos in enumerate(pair):
            count = len(range(shards.rank, pos + 1, shards.world))
            expected[row, :count] = torch.arange(count, dtype=torch.int32)
        lengths.copy_(shards.local_tokens(positions + 1))
        own.copy_(expected.flip(1))
        dcp.merge_owned_topk(*args, gate=gate, order_short=True, **merge_args)
        torch.testing.assert_close(own.cpu(), expected)


def check_global(dcp, shards):
    # One long row activates the collective for both rows. Only local index 3 on rank zero loses.
    gate = torch.empty(1, dtype=torch.int32, device='cuda')
    dcp.compute_merge_gate(torch.tensor([2, TOPK], device='cuda'), gate, topk=TOPK)
    if gate.item() != 1:
        raise ValueError('a mixed batch skipped the global merge at the top-k boundary')
    rank = shards.rank
    width = TOPK // shards.world
    lengths = [len(range(rank, 3, shards.world)), width + int(rank == 0)]
    scores = torch.full((2, shards.world, TOPK), -torch.inf, device='cuda')
    for owner in range(shards.world):
        scores[0, owner, :len(range(owner, 3, shards.world))] = 0
        scores[1, owner, :width + int(owner == 0)] = 1
    scores[1, 0, width - 3] = -1
    own = torch.full((2, TOPK), -1, dtype=torch.int32)
    expected = own.clone()
    for row, length in enumerate(lengths):
        own[row, :length] = torch.arange(length - 1, -1, -1, dtype=torch.int32)
        keep = [i for i in range(length) if not (row == 1 and rank == 0 and i == 3)]
        expected[row, :len(keep)] = torch.tensor(keep, dtype=torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32, device='cuda')
    for flag in (gate, None):
        positions = own.cuda()
        dcp.merge_owned_topk(scores.flatten(1), positions, lens, positions, shards, gate=flag, order_short=True)
        torch.testing.assert_close(positions.cpu(), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    args = parser.parse_args()
    recipes = args.recipes.resolve(strict=True)
    sys.path[:0] = [str(args.engine.resolve(strict=True)), str(recipes)]
    from hyperflare_recipes.recipes.mistral5 import dcp

    if not Path(dcp.__file__).resolve().is_relative_to(recipes):
        raise ValueError('loaded a different recipe checkout')
    device = 'cpu' if triton.knobs.runtime.interpret else 'cuda'
    for world in (2, 4):
        for rank in range(world):
            shards = dcp.ContextShards.on(rank, world, device)
            check_short(dcp, shards)
            check_decode_reuse(dcp, shards)
            if device == 'cuda':
                check_global(dcp, shards)
        print(f'world={world} {device}: short decode, gate reuse, bypass, padding and strides passed')
    if device == 'cpu':
        print('Triton interpreter only. Prepared CUDA launches and global merges were not tested.')
    else:
        print('Prepared CUDA launches, mixed and ungated merges passed.')


if __name__ == '__main__':
    main()
