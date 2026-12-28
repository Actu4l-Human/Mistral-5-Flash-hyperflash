"""Serve one two-host Spark core with the controller on rank zero."""
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import sys
import time
import tomllib

from client import ApiError
from hyperflare_ready import probe
from stack import LaunchError


def nodes(cluster):
    path = Path.home() / '.config/flare/orbit.toml'
    if not path.is_file():
        raise LaunchError(f'pair both agents and configure [cluster.{cluster}] in {path}')
    with path.open('rb') as stream:
        config = tomllib.load(stream)
    names = config.get('cluster', {}).get(cluster, {}).get('nodes', [])
    if (not isinstance(names, list) or len(names) != 2 or names[0] == names[1]
            or names[0] != socket.gethostname()):
        raise LaunchError(f'{path}: cluster {cluster} needs two different nodes, local hostname first')
    return names


def preflight():
    cluster = os.environ['FLARE_CLUSTER']
    names = nodes(cluster)
    binary = os.environ['FLARE_BIN']
    if not Path(binary).is_file():
        raise LaunchError(f'install the pinned Flare release on both nodes first: missing {binary}')
    version = subprocess.check_output([binary, '--version'], text=True, timeout=10).strip()
    if version != 'flare ' + os.environ['STACK_RELEASE']:
        raise LaunchError(f'expected Flare {os.environ["STACK_RELEASE"]}, found {version}')
    subprocess.run([binary, 'orbit', 'check', '--cluster', cluster], check=True)
    check_memory(names)
    return names


def check_memory(names):
    import orbit_memory
    minimum = int(os.environ.get('ORBIT_MIN_AVAILABLE_GIB', 0))
    peer = os.environ.get('ORBIT_RECLAIM_PEER')
    if peer:
        try:
            orbit_memory.check_pair(peer, names[1], minimum)
        except RuntimeError as exc:
            raise LaunchError(str(exc)) from exc
    else:
        available = orbit_memory.available()
        if available < minimum:
            raise LaunchError(f'local MemAvailable is {available:.1f} GiB; need at least {minimum} GiB before launch')


def commands(args, core, group, leader):
    binary = args.binary
    publisher = args.publisher or str(Path(os.environ['STATE_DIR']) / 'development-publisher.json')
    verify = ['--tensor-parallel', '2', '--publisher-keys', publisher]
    if args.trust_store:
        verify += ['--trust-store', args.trust_store]
    inspect = [binary, 'inspect', core, *verify, '--json']
    run = [binary, 'orbit', 'run', f'{leader}:{core}', '--cluster', os.environ['FLARE_CLUSTER'],
           '--name', group, '--executable', binary, *verify, '--gpus', '0', '--verify-weights',
           '--no-advertise', '--host', '127.0.0.1', '--port', str(args.port),
           '--served-model-name', args.model, '--max-concurrency', str(args.parallel),
           '--kv-cache-limit', str(args.context), '--scheduler-policy', args.policy,
           '--memory-limit=-6GiB', '--detach']
    if os.environ.get('ORBIT_DRAFT_LIMIT'):
        run.extend(['--mtp-draft-tokens', os.environ['ORBIT_DRAFT_LIMIT']])
    if args.key_file:
        run.extend(['--api-key-file', args.key_file])
    return inspect, run


def preview(args, core):
    print(f'Hyperflare {args.version}: two Spark agents, local rank zero, GPU 0 per node')
    print(shlex.join([args.binary, 'orbit', 'check', '--cluster', os.environ['FLARE_CLUSTER']]))
    for cmd in commands(args, core, '<unique-group>', '<rank-zero>'):
        print(shlex.join(cmd))


def validate_core(report, parallel):
    ranks = report.get('ranks', [])
    if len(ranks) != 2 or any(r.get('architecture') != [12, 1] or (r.get('roce') or {}).get('world') != 2
                              or r['roce'].get('rank') != i for i, r in enumerate(ranks)):
        raise LaunchError('expected a two-host TP2 core with two SM121 RoCE ranks')
    prep = report.get('preparation') or {}
    if (prep.get('checkpoint_repository') != os.environ['PINNED_MODEL']
            or prep.get('checkpoint_revision') != os.environ['PINNED_REVISION']):
        raise LaunchError('core does not match the pinned checkpoint and revision')
    if (report.get('model', {}).get('max_active') or 0) < parallel:
        raise LaunchError('core concurrency is too small; run scripts/prepare.sh with the requested PARALLEL')


def read_record(path):
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or not re.fullmatch(r'orbit-[0-9a-f]{32}', data.get('group', ''))
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', data.get('cluster', ''))
            or not Path(data.get('binary', '')).is_absolute()):
        raise LaunchError('invalid Orbit service record; refusing to stop any group')
    return data


def active_ranks(data, timeout):
    # In 0.8.0 both ls and stop can succeed with an unreachable agent.
    output = subprocess.check_output([data['binary'], 'orbit', 'ls', '--cluster', data['cluster']],
                                     timeout=timeout, text=True)
    active = set()
    for line in output.splitlines():
        if 'unreachable:' in line:
            raise LaunchError('Orbit agent unreachable; retaining the service record')
        fields = line.split()
        if fields[:1] == [data['group']]:
            if len(fields) < 6 or fields[5] not in ('running', 'sleeping', 'exited'):
                raise LaunchError('unrecognized Orbit group status; retaining the service record')
            if fields[5] != 'exited':
                active.add((fields[2], int(fields[3])))
    return active


def stop(record, timeout):
    if not record.exists():
        print('No managed Orbit group.')
        return
    data = read_record(record)
    if nodes(data['cluster']) != data['nodes']:
        raise LaunchError('Orbit membership changed; restore the original cluster before stopping')
    subprocess.run([data['binary'], 'orbit', 'stop', data['group'], '--cluster', data['cluster']],
                   check=True, timeout=timeout)
    if active_ranks(data, timeout):
        raise LaunchError('Orbit ranks are still stopping; retry ./stop.sh')
    record.unlink()


def start(args, record, get_core, key):
    cluster = os.environ['FLARE_CLUSTER']
    members = nodes(cluster)
    if args.mode == 'restart':
        stop(record, args.stop_timeout)
    existing = read_record(record) if record.exists() else None
    if existing is None:
        with socket.socket() as sock:
            # Match Flare's listener: draining connections are not live listeners.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', args.port))
            sock.listen()
    elif not args.core and not args.marker.is_file():
        raise LaunchError('managed Orbit group exists; stop it before exporting a new core')
    group = existing['group'] if existing else 'orbit-' + secrets.token_hex(16)
    core = get_core()
    if not existing:
        preflight()
    inspect, run = commands(args, core, group, members[0])
    data = dict(group=group, cluster=cluster, nodes=members, binary=args.binary,
                release=args.version, revision=os.environ['PINNED_REVISION'], command=run)
    url = f'http://127.0.0.1:{args.port}'
    expected_ranks = {(node, rank) for rank, node in enumerate(members)}
    if existing:
        if existing != data:
            raise LaunchError('Orbit settings changed; use ./start.sh restart')
        if active_ranks(data, args.inspect_timeout) != expected_ranks:
            raise LaunchError('Orbit group is incomplete; use ./start.sh restart')
        try:
            probe(url, args.model, key, args.wait, args.ready_chat)
        except ApiError as exc:
            raise LaunchError(f'managed group is not ready; use ./start.sh restart: {exc}') from exc
        print(f'Using managed Orbit group {group} at {url}/v1')
        return group
    report = json.loads(subprocess.check_output(inspect, timeout=args.inspect_timeout))
    validate_core(report, args.parallel)
    # Save the unique group before dispatch so a disconnected controller can still stop it.
    temp = record.with_suffix('.tmp')
    temp.write_text(json.dumps(data) + '\n')
    temp.replace(record)
    try:
        subprocess.run(run, check=True)
        deadline = time.monotonic() + args.wait
        while True:
            try:
                probe(url, args.model, key, deadline - time.monotonic(), args.ready_chat)
                if active_ranks(data, args.inspect_timeout) != expected_ranks:
                    raise LaunchError('Orbit did not start both expected ranks')
                break
            except ApiError as exc:
                if time.monotonic() >= deadline:
                    raise LaunchError(f'group {group} failed readiness: {exc}') from exc
                time.sleep(1)
    except (OSError, ValueError, LaunchError, subprocess.SubprocessError, KeyboardInterrupt):
        stop(record, args.stop_timeout)
        raise
    print(f'Group {group} ready at {url}/v1', flush=True)
    return group


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['--after-verify']:
            check_memory(nodes(os.environ['FLARE_CLUSTER']))
        else:
            preflight()
    except (OSError, ValueError, LaunchError, subprocess.SubprocessError) as exc:
        sys.exit(f'Hyperflare: {exc}')
