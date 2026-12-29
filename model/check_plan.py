"""Check the actual export arguments against pinned Ignition without importing CUDA or loading weights."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--ordered-dsa', action='store_true',
                         help='check ordered-v2 aliases and context-parallel eligibility, not MTP execution')
    variant.add_argument('--experiment', default='', help='use the matching FLASH_EXPERIMENT preparation plan')
    args = parser.parse_args()
    sys.path[:0] = [str(args.engine.resolve(strict=True)), str(args.recipes.resolve(strict=True))]
    from ignition.cli import parse_args
    from ignition.cli.preparation import resolve_parameters
    from ignition.errors import CapacityError
    from ignition.planning import Gpu, plan
    from hyperflare_recipes.recipes import recipes, resolve

    def devices(free):
        return tuple(Gpu(i, 'NVIDIA GB10', f'GPU-{i}', 125 << 30, size << 30, (12, 1), True)
                     for i, size in enumerate((120, free)))

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / 'config.toml'
        config.write_text('')
        for profile, manifest in [('unbound', 'checkpoint.json'), ('control', 'control.json')]:
            pin = json.loads((root / 'model' / manifest).read_text())
            for mtp, vision, lanes, chunk in [('0', '0', '1', '512'), ('5', '0', '1', '512'),
                                             ('0', '1', '2', '4096'), ('3', '1', '2', '4096'),
                                             ('3', '1', '2', '3136')]:
                env = dict(PATH='/usr/bin:/bin', HOME=tmp, STATE_DIR=tmp, DRY_RUN='1', FLARE_PROFILE=profile,
                           STACK_NO_DOTENV='1', COMPILE_FORWARDS='0' if mtp == '3' else '1',
                           PACK_LM_HEAD='1' if chunk == '3136' else '0',
                           MTP_DRAFT_TOKENS=mtp, VISION=vision, PARALLEL=lanes, PREFILL_CHUNK_SIZE=chunk,
                           ORDERED_DSA='1' if args.ordered_dsa else '0', FLASH_EXPERIMENT=args.experiment,
                           HF_HUB_OFFLINE='1')
                preview = subprocess.check_output(['scripts/prepare.sh'], cwd=root, env=env, text=True)
                cmd = shlex.split(next(line.removeprefix('Would run: ') for line in preview.splitlines()
                                       if line.startswith('Would run: ')))
                alias = cmd[cmd.index('prepare') + 1]
                extra = cmd[cmd.index('--') + 1:]
                extra[extra.index('--config') + 1] = str(config)
                parsed = parse_args(['export', alias, '--ranks', '2', '--gpus', '0', *extra], recipes=recipes())
                model = resolve(alias)
                ckpt = model.checkpoint
                if (ckpt.repository, ckpt.revision) != (pin['repository'], pin['revision']):
                    raise ValueError(f'{profile}: exporter selected a different checkpoint')
                params = resolve_parameters(model, parsed, multi_host=True, world_size=2)
                if args.ordered_dsa or args.experiment == 'short-v1':
                    if not params.context_parallel.enabled:
                        raise ValueError('the DSA experiment requires context-parallel attention')
                    if mtp != '0' and params.localspark.mtp_local_window is not None:
                        raise ValueError('local-window MTP bypasses the draft merge')
                options = dict(parameters=params, selected=(0, 1))
                if mtp == '3' and (params.compiled_forwards or 4 not in params.speculation.widths
                                   or params.vision.image_concurrency != 1):
                    raise ValueError('combined profile must allow direct capture, MTP-3 and vision')
                if mtp == '5' and (not {4, 6}.issubset(params.speculation.widths)
                                   or params.speculation.mtp_only
                                   or params.speculation.effective_token_capacity(1) < 6):
                    raise ValueError('adaptive core must support draft limits 0, 3, 5')
                for minimum in range(100, 113):
                    try:
                        result = plan(model.recipe, ckpt, devices(minimum), **options)
                        break
                    except CapacityError:
                        continue
                else:
                    raise ValueError(f'{profile}: exceeds 112 GiB per rank')
                if result.world_size != 2 or not result.fits:
                    raise ValueError(f'{profile}: no fitting TP2 deployment')
                for too_small in (88, minimum - 1):
                    try:
                        plan(model.recipe, ckpt, devices(too_small), **options)
                    except CapacityError:
                        continue
                    raise ValueError(f'recheck the admission floor: planner accepted {too_small} GiB')
                print(f'{profile} MTP={mtp} vision={vision} lanes={lanes} chunk={chunk}: '
                      f'first fitting whole-GiB peer budget is {minimum}')


if __name__ == '__main__':
    main()
