"""Orbit serves a single private API on the controller."""
from pathlib import Path

ORBIT_TP2 = True


def core_marker(parallel, env):
    mtp, vision, chunk = env['MTP_DRAFT_TOKENS'], env['VISION'], env['PREFILL_CHUNK_SIZE']
    suffix = '' if (parallel, mtp, vision, chunk) == (1, '0', '0', '512') else f'-p{parallel}-c{chunk}'
    if env['COMPILE_FORWARDS'] == '0':
        suffix += '-no-compile'
    if env['PACK_LM_HEAD'] == '1':
        suffix += '-bf12'
    if env.get('ORDERED_DSA') == '1':
        suffix += '-ordered-dsa-v2'
    name = f"core-{env['FLARE_PROFILE']}-{env['STACK_RELEASE']}-{env['PINNED_REVISION']}"
    return Path(env['STATE_DIR']) / f'{name}-tp2-mtp{mtp}-v{vision}{suffix}.path'


def configure(args, env):
    from stack import LaunchError
    if args.host != '127.0.0.1':
        raise LaunchError('use a tunnel to the rank-zero loopback API, not a public HOST')
    for key in ('PREFIX_CACHE_DISK_GIB', 'PREFIX_COALESCE_MS', 'SCHEDULER_COST_CACHE'):
        if env.get(key, '0') != '0':
            raise LaunchError(f'{key} is not supported by this Orbit profile')


def ready_request(args, env):
    return {'reasoning_effort': 'low', 'max_tokens': 256, 'temperature': 1.0,
            'chat_template_kwargs': {}}


if __name__ == '__main__':
    import os

    print(core_marker(int(os.environ['PARALLEL']), os.environ))
