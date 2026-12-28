"""Run local, synthetic dual-Spark qualification probes; print one JSON result per request."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import secrets
from pathlib import Path
import struct
import sys
import threading
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bench
import client


def api(path, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', 8888, timeout=60)
    try:
        conn.request('GET' if body is None else 'POST', path,
                     json.dumps(body) if body is not None else None, {'Content-Type': 'application/json'})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f'{path}: HTTP {res.status}: {res.read(512)!r}')
        return json.loads(res.read())
    finally:
        conn.close()


def measure(model, kind, prompt, expected, *, cap=384, barrier=None, count=None):
    if barrier:
        barrier.wait(timeout=30)
    start = time.monotonic()
    reply = client.chat([{'role': 'user', 'content': prompt}], model=model, max_tokens=cap,
                        temperature=1.0, reasoning_effort='low', chat_template_kwargs={},
                        stream=True, timeout=2400)
    answer = reply.content.strip()
    if isinstance(expected, list):
        try:
            answer = json.loads(answer)
        except json.JSONDecodeError:
            pass
    if count is not None and (reply.prompt_tokens != count or reply.cached_tokens is None
                              or not 0 <= reply.cached_tokens <= 256):
        raise ValueError('token count changed or prompt freshness could not be confirmed')
    ok = reply.finish_reason == 'stop' and answer == expected
    result = dict(model=model, probe=kind, correct=ok, finish=reply.finish_reason,
                  prompt=reply.prompt_tokens, cached=reply.cached_tokens, generated=reply.completion_tokens,
                  reasoning=reply.reasoning_tokens, ttft=reply.first_token_s, visible=reply.first_visible_s,
                  seconds=reply.seconds, prefill=reply.timings.get('prompt_per_second'),
                  decode=reply.timings.get('predicted_per_second'), speculation=reply.speculative)
    if not ok:
        result['answer'] = str(answer)[:200]
    print(json.dumps(result), flush=True)
    if not ok or not reply.last_token_s:
        raise ValueError(f'{kind}: wrong or incomplete output')
    return start + reply.first_token_s, start + reply.last_token_s, reply


def context(model, budget, seed):
    code = f'JASPER-{budget * 37 % 9000 + 1000}'
    size = budget
    for _ in range(5):
        prompt = (bench.prose(size // 2, seed + 2 * budget) + f'\nThe inventory audit confirmation code is {code}.\n'
                  + bench.prose(size // 2, seed + 2 * budget + 1)
                  + '\nWhat is the inventory audit confirmation code? Reply with that code alone.')
        count = api('/tokenize', dict(model=model, messages=[dict(role='user', content=prompt)],
                                      reasoning_effort='low', max_tokens=256))['count']
        if budget - 1024 <= count <= budget - 256:
            break
        size = int(size * (budget - 512) / count)
    else:
        raise ValueError(f'could not size prompt for {budget} tokens')
    measure(model, f'context-{budget}', prompt, code, cap=256, count=count)


def sequence(model, first, barrier=None):
    prompt = (f'Starting at {first}, output exactly 24 consecutive integers in ascending order as a JSON array. '
              'No code block or commentary.')
    return measure(model, f'sequence-{first}', prompt, list(range(first, first + 24)), barrier=barrier)


def image(rgb):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 256, 256, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress((b'\0' + bytes(rgb) * 256) * 256)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', choices=['context', 'decode', 'vision', 'parallel'])
    parser.add_argument('budgets', type=int, nargs='*')
    parser.add_argument('--seed', type=int, help='use the same prose across fresh servers for paired comparisons')
    args = parser.parse_args()
    if bool(args.budgets) != (args.probe == 'context'):
        parser.error('only context takes one or more total token budgets')
    client.API_URL = 'http://127.0.0.1:8888'
    os.environ.update(MODEL='', API_KEY='', SECOND_API_KEY='')
    info = api('/v1/models')['data'][0]
    model = info['id']
    if args.probe == 'context':
        for budget in args.budgets:
            if not 4096 <= budget <= info['max_model_len']:
                parser.error('budget outside loaded model context')
            context(model, budget, args.seed if args.seed is not None else secrets.randbits(32))
    elif args.probe == 'decode':
        for first in (11, 31, 51, 71, 91):
            sequence(model, first)
    elif args.probe == 'parallel':
        barrier = threading.Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(sequence, model, first, barrier) for first in (21, 61)]
            streams = [job.result() for job in jobs]
        if max(t[0] for t in streams) >= min(t[1] for t in streams):
            raise ValueError('no overlapping generation; requests were serialized')
    else:
        for color, rgb in [('blue', (0, 0, 255)), ('red', (255, 0, 0))]:
            measure(model, 'vision-' + color, [dict(type='image_url', image_url=dict(url=image(rgb))),
                    dict(type='text', text='Name the solid color in one lowercase English word.')], color)


if __name__ == '__main__':
    main()
