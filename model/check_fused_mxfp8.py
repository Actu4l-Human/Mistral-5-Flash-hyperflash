"""Check Mistral 5 routed MXFP8 prefill. Default to the CPU interpreter; --cuda needs an idle GPU."""

import argparse
import os
from pathlib import Path
import sys


def check_order():
    @triton.jit
    def row_sums(source, output, WIDTH: tl.constexpr):
        row = tl.program_id(0)
        tl.store(output + row, moe._torch_order_sum_sq(source + row * WIDTH, WIDTH))

    x = torch.randn((8, 1536), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(816))
    x[0].zero_()
    x[1].fill_(0.000423431396484375)
    x[1, 0] = 1.0078125
    x[2] *= torch.exp2(torch.arange(1536).remainder(37).float() - 18)
    result = torch.empty(x.shape[0])
    row_sums[(x.shape[0],)](x, result, WIDTH=x.shape[1], num_warps=4, enable_fp_fusion=False)

    # b12x TorchOrderNorm assigns four contiguous elements per thread, stepping 512 columns.
    vectors = x.float().square().view(len(x), -1, 128, 4).transpose(1, 2).flatten(2)
    totals = torch.zeros_like(vectors[:, :, 0])
    for term in vectors.unbind(2):
        totals.add_(term)
    totals = totals.view(len(x), 4, 32)
    for axis in (2, 1):
        while totals.size(axis) > 1:
            lo, hi = totals.chunk(2, dim=axis)
            totals = lo + hi
    torch.testing.assert_close(result, totals.flatten(), rtol=0, atol=0)
    # A padded block-32 tree instead gives 1.0159612894058228, crossing a BF16 rounding boundary.
    if result[1].item() != 1.0159618854522705:
        raise AssertionError('lost the 1536-wide Torch-order rounding case')


def check_views():
    for width in (1536, 5632):
        backing = torch.empty((258, width), dtype=torch.bfloat16)
        for rows in (256, 129, 128):
            raw = backing.view(torch.uint8).flatten()
            raw.fill_(0xA5)
            mx = moe._prefill_mx_view(backing[:rows])
            for tag, plane in enumerate(mx.bases, 1):
                plane.view(torch.uint8).fill_(tag)
            for tag, plane in enumerate(mx.bases, 1):
                start = plane.data_ptr() - raw.data_ptr()
                end = start + plane.nbytes
                if start < 0 or start % 256 or end > backing[:rows].nbytes or not (raw[start:end] == tag).all():
                    raise AssertionError('activation planes overlap or escaped the scratch prefix')
            if not (backing[rows:].view(torch.uint8) == 0xA5).all():
                raise AssertionError('MXFP8 tail store escaped the scratch prefix')


def check_cuda():
    from b12x.preparation import PreparationSession
    from b12x.preparation.types import require_prepared
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
    from hyperflare_recipes.recipes.mistral5.weights import pack_prequantized_mxfp8_with_qscale
    from hyperflare_recipes.recipes.mistral5.wide_residual import PreparedWideWriteDualRead
    from ignition.preparation.scratch import ScratchArena

    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    generator = torch.Generator(device=device).manual_seed(817)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16, device=device)

    for rows, width, output_width in ((129, 1536, 5632), (256, 5632, 1536)):
        source = rand(rows, width)
        source[0].zero_()
        source[1].fill_(0.000423431396484375)
        source[1, 0] = 1.0078125
        gain = rand(width)
        gain[0] = 1.46875
        normed = torch.empty_like(source)
        mx = moe._prefill_mx_view(torch.empty_like(source))
        weight = pack_prequantized_mxfp8_with_qscale(
            rand(output_width, width).to(torch.float8_e4m3fn),
            torch.full((output_width, width // 32), 0.03125, device=device),
        )
        out = torch.empty((rows, output_width), dtype=torch.bfloat16, device=device)
        arena = ScratchArena(device)
        arena.reserve(32 << 20)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            projection = QuantizedProjection(normed, weight, out, session=session, name='packed', workspace=arena)
            a16 = QuantizedProjection(normed, weight, out, session=session, name='a16', workspace=arena,
                                       activation_mode='a16')
            if width == 1536:
                norm = PreparedTorchRMSNorm(source, gain, normed, eps=1e-5, session=session, name='norm')
                fused = moe._prepare_routed_norm_mxfp8(source, gain, mx, 1e-5)
            else:
                streams = rand(rows, 3, width)
                logits = rand(3).float()
                wide = dict(read_logit_2=logits, norm_weight_2=gain, store_normed_2=True, emit_mxfp8_1=True)
                plain = PreparedWideWriteDualRead(streams, -logits, gain, **wide)
                both = PreparedWideWriteDualRead(streams, -logits, gain, emit_mxfp8_2=True, **wide)
            arena.finalize()
            arena.freeze()
            if moe._bind_packed_mxfp8(a16, mx) is not None:
                raise AssertionError('fused an A16 projection')
            consume = moe._bind_packed_mxfp8(projection, mx)
            if consume is None:
                raise AssertionError('prefill failed to bind the packed MXFP8 projection')
            state = require_prepared(projection.plan, 'gemm.blockscaled_precision', device)
            sf_start = state.offsets[0]
            session.freeze()
            for poison in (0xFF, 0xA5):
                for plane in mx.bases:
                    plane.view(torch.uint8).fill_(poison)
                if width == 1536:
                    norm(source)
                else:
                    _, first, _ = plain(streams, out_2=normed)
                expected = projection(normed).clone()
                if width == 1536:
                    fused()
                else:
                    _, other_first, shortcut = both(streams, mxfp8_out_2=mx)
                    torch.testing.assert_close(other_first[0], first[0], atol=0, rtol=0)
                    torch.testing.assert_close(shortcut[0], normed, atol=0, rtol=0)
                # The unfused packed plan leaves its activation and physical scale bytes in its arena.
                torch.testing.assert_close(mx.values.view(torch.uint8).flatten(), projection.workspace[:mx.values.nbytes])
                torch.testing.assert_close(mx.scale_mma.flatten(),
                                           projection.workspace[sf_start:sf_start + mx.scale_mma.nbytes])
                actual = consume()
                torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16))
                scales = mx.scale_mma.permute(0, 1, 4, 3, 2, 5).reshape(-1, width // 32)
                torch.testing.assert_close(scales[:rows], mx.scale_rows[0])
                if not (scales[rows:] == 127).all():
                    raise AssertionError('MMA scale tail was not initialized')
                if width == 1536:
                    source.neg_()
                else:
                    streams.neg_()
        print(f'{rows}x{width} CUDA packed projection matched; A16 bypass and scale tails passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    os.environ['TRITON_INTERPRET'] = '0' if args.cuda else '1'
    recipes = args.recipes.resolve(strict=True)
    sys.path[:0] = [str(args.engine.resolve(strict=True)), str(recipes)]
    import torch
    import triton
    import triton.language as tl
    from hyperflare_recipes.recipes.mistral5 import moe

    if not Path(moe.__file__).resolve().is_relative_to(recipes):
        raise ValueError('loaded a different recipe checkout')
    if not args.cuda:
        torch.set_num_threads(1)
        check_order()
        check_views()
        print('CPU interpreter: Torch-order sum and scratch bounds passed; CUDA packing and GEMM not tested.')
    else:
        check_cuda()
