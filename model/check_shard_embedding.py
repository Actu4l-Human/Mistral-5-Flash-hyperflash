"""Check the embed-v1 plan and BF16 column loads on CPU, without a model snapshot."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


NAME = 'tok_embeddings.weight'
CHECK = unittest.TestCase()


def check_plans():
    from ignition.errors import UsageError
    from ignition.parameters import ParameterScope
    from ignition.planning import Gpu, plan
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    gpus = tuple(Gpu(i, 'NVIDIA GB10', f'GPU-{i}', 125 << 30, 120 << 30, (12, 1), True) for i in range(2))
    params = replace(RECIPE.parameters, multi_host=True, max_concurrency=2, compiled_forwards=False)
    checkpoints = {c.alias: c for c in RECIPE.checkpoints}
    for alias in ('mistral5-flash-unbound-embed-v1', 'mistral5-flash-pruned-mxfp4-embed-v1'):
        checkpoint = checkpoints[alias]
        result = plan(RECIPE, checkpoint, gpus, parameters=params, selected=(0, 1))
        ctx = result.parameter_context
        CHECK.assertEqual(result.parameters.filter_world_sizes((1, 2, 4, 8), ctx), (2,))
        entries = result.parameters.manifest_parameters(ctx)
        CHECK.assertIn(('mistral5.embedding_layout', ParameterScope.TARGET_WEIGHT, 'col_shard'), entries)
        with CHECK.assertRaises(UsageError):
            replace(params, multi_host=False).validate(ctx)
        with CHECK.assertRaises(UsageError):
            params.validate(replace(ctx, world_size=4))
        with CHECK.assertRaises(UsageError):
            params.validate(replace(ctx, tp_sizes=(1, 2)))
    return result


def fixture_config():
    # Keep Flash's actual row width but only eight vocabulary entries.
    return dict(
        dim=5632, n_layers=2, head_dim=256, hidden_dim=512, n_heads=32, n_kv_heads=1,
        rope_theta=10000, norm_eps=1e-5, vocab_size=8, max_position_embeddings=8192,
        nope='nope', hybrid_layer_pattern='ME', ffn_type='squared_relu', squared_relu_tanh_clamp_scale=16,
        gdp=dict(n_qk_heads=2, n_v_heads=2, qk_head_dim=128, v_head_dim=64, conv_kernel_size=4,
                 num_householder=3, output_gate='mamba2', decay=dict(activation='softplus')),
        dsa=dict(topk=2048, n_heads=8, head_dim=128, rope_head_dim=0, norm_eps=1e-5),
        moe=dict(num_experts=4, num_experts_per_tok=2, num_expert_groups=1, num_expert_groups_per_tok=1,
                 routed_scale=1, expert_hidden_dim=512, num_shared_experts=1, expert_latent_dim=128,
                 renorm_strategy='NORMALIZED_SIGMOID', route_every_n=1, first_k_dense_replace=0),
        residual=dict(num_residuals=3, write_init_scale=1, retention=dict(init=0, max_forget=0.1)),
        mxfp4_pruned_experts=dict(format='ml5_mxfp4_pruned_v1', blocks={'0': [[4, 256]]}),
    )


def fixture(path, torch):
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes.mistral5.weights import inspect_mistral5_checkpoint

    (path / 'params.json').write_text(json.dumps(fixture_config()))
    table = torch.arange(8 * 5632, dtype=torch.int32).remainder_(251).sub_(125).to(torch.bfloat16).view(8, 5632)
    table[0, 0] = -0.0
    save_file({NAME: table}, str(path / 'model.safetensors'))
    manifest = inspect_mistral5_checkpoint(path)
    return replace(manifest, config=replace(manifest.config, shard_embeddings=True)), table


class CpuTransfer:
    """Stand in for the CUDA-only b12x transfer session, including flush ordering."""
    def __init__(self):
        self.pending = []

    def __call__(self, dest, source):
        self.pending.append((dest, source))
        return True

    def flush(self):
        for destination, source in self.pending:
            destination.copy_(source)
        self.pending.clear()


def check_loads(manifest, table, torch):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5 import decoder, weights
    from ignition.preparation import provenance

    def allocate(name, shape, dtype):
        view = torch.empty(shape, dtype=dtype)
        return SimpleNamespace(host_view=view, device_view=view, nbytes=view.nbytes)

    cfg = manifest.config
    first = TensorParallelShard(0, 2)
    replicated = replace(cfg, shard_embeddings=False)
    CHECK.assertEqual(weights.planned_shard_shapes(replicated, first)['embedding'], (8, 5632))
    with CHECK.assertRaises(ValueError):
        weights.planned_shard_shapes(cfg, TensorParallelShard(0, 1))
    with CHECK.assertRaises(ValueError):
        weights.planned_shard_shapes(replace(cfg, dim=5696), first)
    for bad in (dict(shape=(8, 2816)), dict(dtype='F16')):
        invalid = replace(manifest, tensors={NAME: replace(manifest.tensors[NAME], **bad)})
        with CHECK.assertRaises(ValueError):
            weights.Mistral5WeightLoader(invalid, 'cpu', shard=first).load_embeddings()

    ids = torch.tensor([7, 0, 3, 7, 4])
    for mode in ('resident', 'temporary', 'mapped', 'mapped-remote'):
        source = replace(manifest, snapshot=manifest.snapshot / 'remote') if mode == 'mapped-remote' else manifest
        parts = []
        for rank in range(2):
            shard = TensorParallelShard(rank, 2)
            expected = weights.planned_shard_shapes(cfg, shard)['embedding']
            CHECK.assertEqual(expected, (8, 2816))
            loader = weights.Mistral5WeightLoader(source, 'cpu', shard=shard,
                                                  host_allocator=None if mode == 'resident' else allocate)
            loader._session = CpuTransfer()
            loader._sources = {NAME: table}
            part = loader.load_embeddings(temporary=mode == 'temporary')
            CHECK.assertEqual(part.shape, expected)
            CHECK.assertEqual(part.dtype, torch.bfloat16)
            CHECK.assertTrue(part.is_contiguous())
            CHECK.assertEqual(part.untyped_storage().nbytes(), table.nbytes // 2)
            CHECK.assertEqual(loader.mapped_host_bytes, part.nbytes if mode.startswith('mapped') else 0)
            record = provenance.lookup(part)
            CHECK.assertEqual(record['packing'], 'bfloat16')
            origin, = record['sources']
            CHECK.assertEqual(origin['tensor'], NAME)
            CHECK.assertEqual(origin['ranges'], ((0, 8), (2816 * rank, 2816 * (rank + 1))))
            parts.append(part)
        CHECK.assertTrue(torch.equal(torch.cat(parts, dim=1).view(torch.int16), table.view(torch.int16)))
        for tokens in (ids, ids[:1]):
            got = torch.cat([torch.nn.functional.embedding(tokens, t) for t in parts], dim=1)
            CHECK.assertTrue(torch.equal(got.view(torch.int16), table[tokens].view(torch.int16)))

    output = torch.empty((len(ids), 5632), dtype=torch.bfloat16)
    for config, weight in ((replicated, parts[0]), (cfg, table), (cfg, parts[0])):
        with CHECK.assertRaises(ValueError):
            decoder.prepare_token_embedding(config, first, weight, ids, output, scratch=torch.empty_like(output),
                                             runtime=None, coordinator=None, session=None, name='probe')


def check_capacity(plan, manifest, torch):
    from hyperflare_recipes.recipes.mistral5 import bootstrap, recipe

    # Stop at rank launch and transport allocation. No process group or CUDA context is created.
    with patch('ignition.preparation.rank_group.prepare_group', lambda snapshot, config, *a, **kw: config):
        config = recipe.prepare(manifest.snapshot, plan, compile_forwards=False, kernel_cache=None,
                                progress=None, ranks=SimpleNamespace(hosts=('a', 'b')))
    with CHECK.assertRaises(ValueError):
        replace(config, devices=(0, 1), hosts=None)
    def transport(group, device, **kwargs):
        return SimpleNamespace(max_gather_bytes=kwargs['gather_bytes'])

    with patch.object(bootstrap, 'create_roce_runtime', transport):
        options = dict(slots=2, world_size=2, group=object(), device=torch.device('cpu'), core_storage=None)
        with CHECK.assertRaises(ValueError):
            bootstrap._collective_runtimes(config, manifest.config, coordinator=None, **options)
        runtime, *_ = bootstrap._collective_runtimes(config, manifest.config,
                                                     coordinator=SimpleNamespace(spans_hosts=True), **options)
    CHECK.assertGreaterEqual(runtime.max_gather_bytes, config.prefill_chunk_size * 2816 * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    args = parser.parse_args()
    engine, recipes = args.engine.resolve(strict=True), args.recipes.resolve(strict=True)
    sys.path[:0] = [str(engine), str(recipes)]
    plan = check_plans()
    import torch
    from ignition import planning
    from hyperflare_recipes.recipes.mistral5 import weights

    if not (Path(weights.__file__).resolve().is_relative_to(recipes)
            and Path(planning.__file__).resolve().is_relative_to(engine)):
        raise ValueError('loaded a different engine or recipe checkout')
    with tempfile.TemporaryDirectory() as tmp:
        manifest, table = fixture(Path(tmp), torch)
        check_loads(manifest, table, torch)
        check_capacity(plan, manifest, torch)
    print('embed-v1 CPU: TP2 plans, BF16 loads, provenance, exact rows and gather sizing passed.')
    print('CUDA capture and real RoCE communication were not tested.')


if __name__ == '__main__':
    main()
