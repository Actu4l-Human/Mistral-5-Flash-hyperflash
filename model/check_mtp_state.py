"""Compare Mistral 5 MTP convolution rollback with sequential history on CPU or one idle GPU."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys


def check_round(spec, short_conv, metadata, shared, lengths, emitted, *, copy):
    import torch
    import triton

    device = shared.device
    layers, _, _, channels = shared.shape
    batch = len(lengths)
    # Noncontiguous slot strides match a pool with other state between requests.
    cache = torch.arange(layers * (2 * batch + 1) * (channels + 8) * 6, device=device)
    cache = (1 + cache.remainder(113)).to(torch.bfloat16).view(layers, -1, channels + 8, 6)[:, :, :channels]
    expected = cache.clone()
    state = spec.ConvSpeculativeState(
        num_layers=layers, max_seqs=batch, conv_dim=channels, device=device, max_width=4,
        null_state_index=0, allocate_verify_inputs=False, snapshot=shared[:, :batch],
    )
    state.bind_conv_states(cache, index_dtype=torch.int64)
    state.snapshot_history(metadata.initial_state_indices, metadata.num_seqs)

    # Match the packed capacity: Triton's interpreter cannot cast Python range indices in b12x's output-pad loop.
    tokens = sum(lengths)
    x = torch.arange(layers * tokens * channels, device=device).view(layers, tokens, channels)
    x = (-1 - x.remainder(127)).to(torch.bfloat16)
    weights = torch.full((channels, 4), 0.125, device=device, dtype=torch.bfloat16)
    output = torch.empty_like(x[0])
    for layer, conv in enumerate(cache):
        short_conv[(batch + 1, triton.cdiv(channels, 256))](
            x[layer], weights, metadata.query_start_loc, metadata.state_slot_ids,
            metadata.state_is_fresh, metadata.num_accepted_tokens, metadata.num_seqs,
            metadata.num_tokens, conv, output, CHANNELS=channels, STATE_LENGTH=3, STATE_CAPACITY=6,
            stride_state_slot=conv.stride(0), stride_state_channel=conv.stride(1),
            stride_state_position=conv.stride(2), MAX_SPECULATIVE=3, KERNEL_SIZE=4, DILATION=1,
            INPUT_ROW_STRIDE=channels, MAX_SEQS=batch, MAX_TOKENS=tokens, BLOCK_C=256,
            ROUND_CONV=False,
        )

    state.rollback_decode(metadata, torch.tensor(emitted, device=device, dtype=torch.int32))
    offset = 0
    for row, length in enumerate(lengths):
        if not length:
            continue
        slot = int(metadata.state_slot_ids[row])
        dst = slot + batch if copy else slot
        history = expected[:, slot, :, :3].clone()
        if metadata.state_is_fresh[row]:
            history.zero_()
        inputs = x[:, offset:offset + length].transpose(1, 2)
        offset += length
        # b12x stages the first token and all following drafts, zero-padding the unused tail.
        expected[:, slot].zero_()
        expected[:, slot, :, :2] = history[:, :, 1:]
        expected[:, slot, :, 2:2 + length] = inputs
        # Independent reference: shift the 3-token window once per committed input.
        for token in inputs[:, :, :emitted[row]].unbind(-1):
            history = torch.cat((history[:, :, 1:], token.unsqueeze(-1)), dim=-1)
        expected[:, dst, :, :3] = history
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
    if not (shared[:, batch - 1:] == -500).all():
        raise AssertionError('snapshot touched a padded row or another bucket')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true', help='use prepared GPU kernels instead of the CPU interpreter')
    args = parser.parse_args()
    engine, recipes = args.engine.resolve(strict=True), args.recipes.resolve(strict=True)
    sys.path[:0] = [str(engine), str(recipes)]
    os.environ['TRITON_INTERPRET'] = '0' if args.cuda else '1'
    if not args.cuda:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import torch
    from b12x.sequence._short_conv import _speculative_decode_short_conv_kernel
    from hyperflare_recipes.recipes.mistral5 import speculative_state as spec
    from hyperflare_recipes.recipes.mistral5.gdp import GDPMetadata
    from ignition.preparation import triton as preparation

    for module, root in ((spec, recipes), (preparation, engine)):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'loaded {module.__name__} from a different checkout')
    if not args.cuda:
        # Interpreted warmup produces no executable. Bind the real kernel with the
        # recipe's grid and constants so its normal launch_triton path can run it.
        def interpret(kernel, args, grid, **options):
            launches = {grid: partial(kernel[grid], **options)}
            return preparation.PreparedTriton(kernel, launches, args, grid, options)

        spec.prepare_triton = interpret
        torch.set_num_threads(1)
    device = torch.device('cuda:0' if args.cuda else 'cpu')
    # In both groups k=0 rolls back everything, k=1 rejects all drafts but commits
    # the pending input, and k=4 accepts the entire three-draft proposal.
    lengths = [4, 1, 2, 4, 4, 0, 4, 1, 3, 3, 4, 0]
    emitted = [0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 3]
    batch = len(lengths)
    meta = GDPMetadata.allocate(batch, device)
    meta.num_seqs.fill_(batch - 1)
    meta.num_tokens.fill_(sum(lengths))
    meta.query_start_loc[1:].copy_(torch.tensor(lengths, device=device).cumsum(0))
    # A masked prompt in the middle and a padded row with stale, valid slot metadata.
    meta.state_slot_ids.copy_(torch.tensor([5, 4, 3, 2, 1, -1, 6, 7, 8, 9, 10, 11], device=device))
    meta.state_is_fresh[6:11].fill_(True)
    meta.initial_state_indices.copy_(torch.where(meta.state_is_fresh, 0, meta.state_slot_ids.clamp_min(0)))
    for copy in (False, True):
        meta.final_state_indices.copy_(torch.where(meta.state_slot_ids < 0, 0, meta.state_slot_ids + batch * copy))
        for columns in (1, 3):
            shared = torch.full((2, 16, columns, 264), -500, device=device, dtype=torch.bfloat16)
            check_round(spec, _speculative_decode_short_conv_kernel, meta, shared, lengths, emitted, copy=copy)
    print(f'{device}: b12x Triton verify + MTP rollback passed for fresh, warm, masked and padded rows, '
          '0..4 emitted inputs, in-place and separate destinations, compact and full snapshots')
    if not args.cuda:
        print('CPU interpreter only. CUDA execution and graph capture were not tested.')


if __name__ == '__main__':
    main()
