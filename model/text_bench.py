"""Run paired text workloads on an idle two-lane loopback service. Emit JSONL without completions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify
import quality
from qualify import client


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def counters():
    conn = http.client.HTTPConnection('127.0.0.1', 8888, timeout=10)
    try:
        conn.request('GET', '/metrics')
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'metrics HTTP {response.status}')
        lines = response.read().decode().splitlines()
    finally:
        conn.close()
    # Mixed steps update the live lane counters but not the standalone speculative graph counters.
    names = {'flare_speculative_draft_tokens': 'depth', 'flare_total_kv_tokens': 'context',
             'flare_request_inference_seconds_count': 'requests', 'flare_prefill_tokens_total': 'computed',
             'flare_verification_draft_tokens_total': 'offered', 'flare_accepted_draft_tokens_total': 'accepted',
             'flare_verification_request_rounds_total': 'rounds', 'flare_active_requests': 'active',
             'flare_pending_requests': 'pending', 'flare_parked_requests': 'parked'}
    sums = {'flare_sampling_parameter_clamped_total': 'clamps', 'flare_speculative_gpu_nanoseconds_total': 'gpu_ns',
            'flare_speculative_emitted_tokens_total': 'emitted'}
    result, graphs = {}, {}
    for line in lines:
        if not line.startswith('flare_'):
            continue
        key, value = line.rsplit(' ', 1)
        name = key.partition('{')[0]
        if key in names:
            result[names[key]] = int(value)
        elif name in sums:
            field = sums[name]
            result[field] = result.get(field, 0) + int(value)
        elif name == 'flare_speculative_rounds_total':
            shape = re.fullmatch(r'flare_speculative_rounds_total\{batch="(\d+)",width="(\d+)"\}', key)
            if not shape:
                raise ValueError('unknown speculative graph labels')
            graphs[shape.groups()] = int(value)
    if not set(names.values()) <= result.keys() or 'clamps' not in result:
        raise ValueError('missing server metrics')
    if result.pop('active') or result.pop('pending') or result.pop('parked'):
        raise ValueError('service not idle')
    for field in sums.values():
        if field not in result and result['depth']:
            raise ValueError(f'missing MTP metric: {field}')
        result.setdefault(field, 0)
    return result, graphs


def interval(before, after, requests):
    delta = {k: after[k] - v for k, v in before.items()}
    if (delta['requests'] != requests or delta['depth'] or delta['context'] or delta['clamps']
            or min(delta.values()) < 0 or delta['accepted'] > delta['offered']
            or bool(delta['offered']) != bool(before['depth'])):
        raise ValueError('concurrent traffic, sampling clamp, restart or inconsistent speculation counters')
    return delta


def check_work(delta, rows):
    if any(r['cached'] is None or not r['prompt'] for r in rows):
        raise ValueError('missing prompt counters')
    if (sum(r['prompt'] - r['cached'] for r in rows) != delta['computed']
            or any(sum(r[key] for r in rows) != delta[key] for key in ('offered', 'accepted'))):
        raise ValueError('server and request work counters disagree')


def cache_ok(prompt, cached, history=0):
    if not prompt or cached is None or not 0 <= cached <= prompt:
        return False
    return cached >= history if history else cached == 0


def grade(reply, case):
    category, _, _, expected = case
    if category == 'repair':
        if reply.finish_reason != 'stop' or reply.tool_calls:
            return 'incomplete'
        return 'correct' if reply.content.strip() == expected else 'wrong'
    calls = [{'type': 'function', 'function': call} for call in reply.tool_calls]
    try:
        return quality.judge(category, expected, reply.finish_reason, reply.content, calls)
    except (ValueError, TypeError, RecursionError):
        return 'invalid'


def measure(model, seed, arm, case, messages, salt, barrier=None, delay=0, *, history=0):
    options = dict(tools=quality.TOOLS, tool_choice='auto') if case[0] == 'tool' else {}
    if barrier:
        barrier.wait(timeout=10)
    if arm == 'staggered' and case[0] == 'tool':
        time.sleep(delay)
    start = time.monotonic()
    reply = client.chat(messages, stream=True, model=model, seed=seed, cache_salt=salt,
                        timeout=180, **quality.SETTINGS, **options)
    end = time.monotonic()
    if not (reply.first_token_s and reply.last_token_s and reply.completion_tokens):
        raise ValueError('missing generation evidence')
    status = grade(reply, case)
    if status == 'correct' and not cache_ok(reply.prompt_tokens, reply.cached_tokens, history):
        status = 'cache-mismatch'
    return dict(arm=arm, case=case[1], seed=seed, status=status, start=start, end=end,
                first=start + reply.first_token_s, last=start + reply.last_token_s,
                ttft=reply.first_token_s, visible=reply.first_visible_s, seconds=reply.seconds,
                prompt=reply.prompt_tokens, cached=reply.cached_tokens, generated=reply.completion_tokens,
                reasoning=reply.reasoning_tokens, prefill_s=reply.prefill_seconds,
                decode=reply.timings.get('predicted_per_second'), offered=reply.timings.get('draft_n', 0),
                accepted=reply.timings.get('draft_n_accepted', 0)), reply.content


def agent(model, seed, lines):
    rng = random.Random(seed)
    entries = [(rng.randrange(100, 999), rng.randrange(100, 999)) for _ in range(lines)]
    source = '\n'.join(f'    "route_{i:04}": [{a}, {b}],' for i, (a, b) in enumerate(entries))
    target = rng.randrange(lines // 4, 3 * lines // 4)
    initial = ('coding', 'lookup', f'Review this Python source:\nLIMITS = {{\n{source}\n}}\n'
               f'What is LIMITS["route_{target:04}"]?{quality.ARRAY}', list(entries[target]))
    messages = [dict(role='user', content=initial[2])]
    session = secrets.token_hex(16)
    row, answer = measure(model, seed, 'initial', initial, messages, session)
    yield row
    if row['status'] != 'correct':
        raise ValueError('incorrect initial lookup, refusing to benchmark a different history')
    repair = ('repair', 'fix-index', 'Fix this line to read the SECOND value instead of the first. '
              'Change only the index. Output just the corrected line, no Markdown.\nlimit = LIMITS[key][0]',
              'limit = LIMITS[key][1]')
    messages.extend([dict(role='assistant', content=answer), dict(role='user', content=repair[2])])
    arms = [('warm', session, row['prompt']), ('cold', secrets.token_hex(16), 0)]
    for arm, salt, history in arms[::1 if seed % 2 else -1]:
        row, _ = measure(model, seed, arm, repair, messages, salt, history=history)
        yield row


def pair_stats(rows):
    start = min(r['start'] for r in rows)
    span = max(r['end'] for r in rows) - start
    correct = sum(r['status'] == 'correct' for r in rows)
    rate = sum(r['generated'] for r in rows) / span if correct == len(rows) else None
    code, tool = rows
    visible = code['visible']
    return dict(seconds=span, tokens_s=rate, correct=correct,
                code_ttft_s=code['first'] - start, tool_done_s=tool['end'] - start,
                code_visible_s=None if visible is None else code['start'] - start + visible,
                overlap=max(r['first'] for r in rows) < min(r['last'] for r in rows))


def pairs(model, seed, stagger_ms):
    names = ('closure', 'ferry') if seed % 2 else ('alias', 'rail')
    cases = [next(c for c in quality.CASES if c[1] == name) for name in names]
    arms = ['serial', 'parallel']
    if stagger_ms:
        arms.append('staggered')
        shift = (seed // 2) % len(arms)
        arms = arms[shift:] + arms[:shift]
    for arm in arms[::1 if seed % 2 else -1]:
        barrier = threading.Barrier(2) if arm != 'serial' else None
        with ThreadPoolExecutor(max_workers=2 if barrier else 1) as pool:
            futures = [pool.submit(measure, model, seed, arm, c, [dict(role='user', content=c[2])],
                                   secrets.token_hex(16), barrier, stagger_ms / 1000) for c in cases]
            rows = [f.result()[0] for f in futures]
        yield from rows
        stats = pair_stats(rows)
        emit(event='pair', arm=arm, seed=seed, **stats)
        if stats['overlap'] != bool(barrier):
            raise ValueError('generation intervals did not match the requested concurrency')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=int, required=True, choices=range(8))
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--lines', type=int, default=256, help='entries in the synthetic Python routing table')
    parser.add_argument('--suite', choices=['all', 'agent', 'pairs'], default='all')
    parser.add_argument('--stagger-ms', type=int, default=0,
                        help='also submit the tool job this many milliseconds after the coding job')
    args = parser.parse_args()
    if not 4 <= args.lines <= 8192 or not 1 <= args.seeds <= 1000:
        parser.error('require 4..8192 lines and 1..1000 seeds')
    if args.stagger_ms and (args.suite == 'agent' or not 1 <= args.stagger_ms <= 1000):
        parser.error('--stagger-ms requires pairs or all and a delay of 1..1000 milliseconds')
    os.environ.update(MODEL='', API_KEY='', SECOND_API_KEY='')
    client.API_URL = 'http://127.0.0.1:8888'
    model = qualify.api('/v1/models')['data'][0]['id']
    before, initial_graphs = counters()
    if before['depth'] != args.depth:
        parser.error(f'unexpected draft limit {before["depth"]}')
    emit(event='start', model=model, context=before['context'], **vars(args))
    rows = []
    for seed in range(args.seeds):
        for name, cases in [('agent', agent(model, seed, args.lines)), ('pairs', pairs(model, seed, args.stagger_ms))]:
            if args.suite not in ('all', name):
                continue
            for row in cases:
                emit(event='request', **row)
                rows.append(row)
    after, graphs = counters()
    delta = interval(before, after, len(rows))
    check_work(delta, rows)
    if not initial_graphs.keys() <= graphs.keys():
        raise ValueError('speculative graph counters disappeared')
    for shape, total in graphs.items():
        rounds = total - initial_graphs.get(shape, 0)
        if rounds < 0:
            raise ValueError('speculative graph counter reset')
        if rounds:
            emit(event='graph', batch=int(shape[0]), width=int(shape[1]), rounds=rounds)
    failures = sum(r['status'] != 'correct' for r in rows)
    for arm in sorted({r['arm'] for r in rows}):
        latencies = sorted(r['seconds'] for r in rows if r['arm'] == arm and r['status'] == 'correct')
        if latencies:
            emit(event='latency', arm=arm, count=len(latencies), median_s=statistics.median(latencies),
                 p95_s=latencies[math.ceil(.95 * len(latencies)) - 1])
    emit(event='end', failures=failures, **{k: v for k, v in delta.items() if k not in ('depth', 'context')})
    return int(bool(failures))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (client.ApiError, OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        emit(event='error', kind=type(exc).__name__, http_status=getattr(exc, 'status', None))
        sys.exit(2)
