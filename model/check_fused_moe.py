"""Check the TP2 Flash MoE planner, direct-capture views and BF16 sums on CPU."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace


LATENT = 1536
HIDDEN = 5632
ROW_BYTES = 2 * (LATENT + HIDDEN)


def check_planner(moe, bootstrap):
    def runtime(limit, *, pipe=0, world=2, algorithm='rocenante'):
        return SimpleNamespace(algorithm=algorithm, world_size=world, max_size=limit, pipe_bytes=pipe)

    cap = 8 * ROW_BYTES
    exact = runtime(cap)
    short = runtime(cap - 16)
    pipe = runtime(ROW_BYTES, pipe=cap)
    for mode in ('decode', 'verify'):
        for rt, rows, expected in (
            (exact, 1, True), (exact, 8, True), (exact, 9, False), (short, 8, False),
            (pipe, 8, True), (pipe, 9, False), (exact, 0, False), (None, 1, False),
            (runtime(cap, world=1), 1, False), (runtime(cap, world=4), 1, False),
            (runtime(cap, algorithm='oneshot'), 1, False), (SimpleNamespace(world_size=2), 1, False),
        ):
            actual = moe.can_fuse_moe_all_reduce(rt, mode, rows, LATENT, HIDDEN)
            if actual != expected:
                raise ValueError(f'{mode} {rows=} {rt=} expected fusion={expected}, got {actual}')
    for mode in ('prefill', 'mixed'):
        if moe.can_fuse_moe_all_reduce(exact, mode, 1, LATENT, HIDDEN):
            raise ValueError(f'{mode} must retain independent reductions')
    for latent, hidden in ((LATENT - 1, HIDDEN + 1), (LATENT, HIDDEN - 1), (0, HIDDEN), (LATENT, 0)):
        if moe.can_fuse_moe_all_reduce(exact, 'decode', 2, latent, hidden):
            raise ValueError('unaligned MoE slice was accepted')
    check_unprepared_width(bootstrap._MTPCollectives)
    caps = (1, 2, 8)
    if bootstrap._fused_moe_rows(caps, LATENT, HIDDEN, short, None) != (1, 2):
        raise ValueError('MTP planned a fused operation beyond runtime capacity')
    if bootstrap._fused_moe_rows(caps, LATENT, HIDDEN, exact, None) != caps:
        raise ValueError('MTP skipped a supported decode capacity')
    wide = runtime(0, pipe=1024 * ROW_BYTES)
    if bootstrap._fused_moe_rows((8, 9, 1024), LATENT, HIDDEN, exact, wide) != (8, 1024):
        raise ValueError('MTP planner used the wrong per-lane transport capacity')


def check_unprepared_width(collectives):
    dispatcher = collectives.__new__(collectives)
    dispatcher._dim = HIDDEN
    dispatcher._latent_dim = LATENT
    dispatcher._fused_moe_ar = {}

    def unexpected(*args):
        raise AssertionError('fused payload was sent to a latent-only reduction')

    dispatcher._latent_ar = {1: unexpected}
    payload = memoryview(bytearray(ROW_BYTES)).cast('H', shape=(1, LATENT + HIDDEN))
    try:
        dispatcher.all_reduce(payload, out=payload)
    except KeyError:
        return
    raise AssertionError('MTP accepted an unprepared payload width')


def check_layout(moe, bootstrap, side_streams, torch):
    cfg = moe.MoEConfig.from_dict(dict(
        num_experts=512, num_experts_per_tok=10, num_expert_groups=1, num_expert_groups_per_tok=1,
        routed_scale=3.16, expert_hidden_dim=7168, num_shared_experts=1, expert_latent_dim=LATENT,
        renorm_strategy='NORMALIZED_SIGMOID', router_bias_space='logit', route_every_n=1,
        first_k_dense_replace=0,
    ))
    make = moe.LatentMoEScratch.allocate
    base = make(8, HIDDEN, cfg, 'cpu', world_size=2, pack_moe=True)
    if make(2, HIDDEN, cfg, 'cpu', world_size=2).fused is not None:
        raise ValueError('unrequested fusion changed eager scratch')
    if make(2, HIDDEN, cfg, 'cpu', world_size=1, pack_moe=True).fused is not None:
        raise ValueError('TP1 allocated collective scratch')
    if make(2, HIDDEN, cfg, 'cpu', world_size=2, allocate_tiered_scratch=True, pack_moe=True).fused is not None:
        raise ValueError('tiered experts must retain separate reductions')
    dispatcher = bootstrap._MTPCollectives.__new__(bootstrap._MTPCollectives)
    dispatcher._dim = HIDDEN
    dispatcher._latent_dim = LATENT
    for rows in (8, 1, 3, 4, 2, 8):
        base.fused.local.fill_(float('nan'))
        base.fused.reduced.fill_(float('nan'))
        lane = base.rows(rows)
        pair = lane.fused
        if pair.local.shape != (rows, LATENT + HIDDEN) or pair.local.dtype != torch.bfloat16:
            raise ValueError('wrong packed payload geometry')
        if (pair.local.data_ptr() != base.fused.local.data_ptr()
                or pair.reduced.data_ptr() != base.fused.reduced.data_ptr()):
            raise ValueError('smaller verify lane allocated fresh payload storage')
        side_streams._check_disjoint(lane.shared.output, [lane.latent], [lane.expert_out])
        side_streams._check_disjoint(pair.local, [], [pair.reduced])
        left = torch.arange(rows * LATENT, dtype=torch.float32).view(rows, LATENT).remainder(137).bfloat16()
        shared = torch.arange(rows * HIDDEN, dtype=torch.float32).view(rows, HIDDEN).remainder(53).neg().bfloat16()
        lane.expert_out.copy_(left)
        lane.shared.output.copy_(shared)
        peer = torch.arange(rows * (LATENT + HIDDEN), dtype=torch.float32).remainder(269).bfloat16()
        peer_latent = peer[:rows * LATENT].view_as(left)
        peer_shared = peer[rows * LATENT:].view_as(shared)

        def sum_ranks(source, output):
            return torch.add(source, peer.view_as(source), out=output)

        dispatcher._fused_moe_ar = {rows: sum_ranks}

        def reduce_bound(source, output, *, dependencies):
            if dependencies[0] is not lane.expert_out or dependencies[1] is not lane.shared.output:
                raise AssertionError('collective does not depend on both producer views')
            return dispatcher.all_reduce(source, out=output)

        reduced_latent, reduced_shared = pair.reduce(reduce_bound, lane.expert_out, lane.shared.output)
        if reduced_latent is not lane.reduced_expert_out or reduced_shared is not lane.reduced_shared_output:
            raise ValueError('collective did not return the bound output views')
        torch.testing.assert_close(reduced_latent, left + peer_latent, rtol=0, atol=0)
        torch.testing.assert_close(reduced_shared, shared + peer_shared, rtol=0, atol=0)
        for buf in (base.fused.local, base.fused.reduced):
            if not buf[rows:].isnan().all():
                raise ValueError('a smaller verify lane overwrote another capacity')
        try:
            pair.reduce(reduce_bound, lane.expert_out.clone(), lane.shared.output)
        except ValueError:
            pass
        else:
            raise ValueError('detached producer would read stale scratch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine.resolve(strict=True)
    recipes = args.recipes.resolve(strict=True)
    sys.path[:0] = [str(engine), str(recipes)]
    import torch
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.mistral5 import bootstrap, moe
    from ignition.preparation import collectives

    for module, root in ((moe, recipes), (bootstrap, recipes), (side_streams, recipes), (collectives, engine)):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'loaded {module.__name__} from a different checkout')
    check_planner(moe, bootstrap)
    check_layout(moe, bootstrap, side_streams, torch)
    print('TP2 Flash CPU checks passed: decoder and MTP capacity, scratch reuse, disjoint views and BF16 sums.')
    print('CUDA graph capture, expert kernels and RoCE transport were not exercised.')


if __name__ == '__main__':
    main()
