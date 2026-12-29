"""Compare vision answers on one running loopback server. Write JSONL to stdout."""
import argparse
import base64
from collections import Counter
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import random
import secrets
import struct
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify


PHOTOS = {
    'chelsea.png': ('596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb',
                    'Which animal is pictured? Choose dog, cat or rabbit.', 'cat'),
    'coffee.png': ('cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7',
                   'What drink is in the cup? Choose juice, milk or coffee.', 'coffee'),
    'rocket.jpg': ('c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c',
                   'What is taking off? Choose rocket, helicopter or airplane.', 'rocket'),
}
COLOR_PHOTOS = {
    'morpho.jpg': ('6375ff80f2b37109b0053a928febb18cad88b36c33f525a7cad587d68ece4d2a',
                   'What color covers most of the butterfly wings, ignoring the black edges?', 'blue'),
    'cornflower.jpg': ('330a5f9cb87b314a6954d69b9b462e497ecbbeeed98395ec7fbb9c6c7bef6769',
                       'What color are the flower petals?', 'blue'),
}
OPEN = 'Name the solid color in one lowercase English word.'
COLORS = {'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255)}
PALETTE = {
    **COLORS, 'navy': (0, 0, 128), 'cyan': (0, 255, 255), 'magenta': (255, 0, 255),
    'yellow': (255, 255, 0), 'skyblue': (135, 206, 235), 'royalblue': (65, 105, 225),
    'white': (255, 255, 255), 'gray': (128, 128, 128), 'black': (0, 0, 0),
}
SIZES = (224, 256, 448, 512)


class Case(NamedTuple):
    category: str
    name: str
    prompt: str
    expected: str
    image: bytes


def photo(path):
    raw = path.read_bytes()
    catalog = COLOR_PHOTOS if path.name in COLOR_PHOTOS else PHOTOS
    if hashlib.sha256(raw).hexdigest() != catalog[path.name][0]:
        raise ValueError(f'{path.name}: unexpected SHA-256, refusing to send')
    return raw


def png(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return buf.getvalue()


def solids():
    from PIL import Image

    for color, rgb in COLORS.items():
        raw = base64.b64decode(qualify.image(rgb).split(',', 1)[1])
        yield Case('open', color, OPEN, color, raw)
        yield Case('choice', color, OPEN + ' Choose from red, green, blue.', color, raw)
        if color == 'blue':
            yield Case('mixed-wording', color, 'Which single color fills this image? Answer only the lowercase English color name.', color, raw)
            yield Case('basic', color, 'What color is this image? Reply with one basic color word.', color, raw)
    for size in (252, 280, 560):
        yield Case('size', f'blue-{size}', OPEN, 'blue', png(Image.new('RGB', (size, size), COLORS['blue'])))


def palette_fixtures(directory):
    from PIL import Image

    for size in SIZES:
        for name, rgb in PALETTE.items():
            path = directory / f'{name}-{size}.png'
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw), formats=['PNG']) as im:
                if (im.mode != 'RGB' or im.size != (size, size) or im.info
                        or im.getcolors() != [(size * size, rgb)]):
                    raise ValueError(f'{path.name}: expected a plain {size}x{size} RGB PNG with pixels {rgb}')
            yield Case(f'palette-{size}', name, OPEN, name, raw)


def color_patterns():
    from PIL import Image, ImageDraw

    yield from solids()
    for color, rgb in COLORS.items():
        for level in (64, 128, 192, 255):
            shade = tuple(level if channel else 0 for channel in rgb)
            yield Case('intensity', f'{color}-{level}',
                       'Which primary color is strongest? Answer red, green or blue in lowercase.',
                       color, png(Image.new('RGB', (280, 280), shade)))

    for a, b in [('red', 'blue'), ('blue', 'green'), ('green', 'red')]:
        im = Image.new('RGB', (420, 140))
        line = ImageDraw.Draw(im)
        for x in range(im.width):
            rgb = tuple(round(u + (v - u) * x / (im.width - 1)) for u, v in zip(COLORS[a], COLORS[b]))
            line.line((x, 0, x, im.height - 1), fill=rgb)
        raw = png(im)
        for edge, color in [('left', a), ('right', b)]:
            yield Case('gradient', f'{a}-{b}-{edge}',
                       f'Name the color at the far {edge} edge. Answer red, green or blue in lowercase.', color, raw)

    for i, position in enumerate(('left', 'middle', 'right')):
        im = Image.new('RGB', (420, 140), 'white')
        draw = ImageDraw.Draw(im)
        colors = ['blue', 'red', 'green']
        for j in range(3):
            draw.rectangle((j * 140 + 6, 6, j * 140 + 133, 133), fill=COLORS[colors[(j - i) % 3]])
        yield Case('swatch', position, 'Which swatch is blue? Answer left, middle or right.', position, png(im))

        scene = Image.new('RGB', (560, 336), '#f5f5f5')
        draw = ImageDraw.Draw(scene)
        circle, roof, door = colors[i:] + colors[:i]
        draw.rectangle((145, 150, 415, 310), fill='#b7b7b7')
        draw.polygon([(120, 150), (280, 30), (440, 150)], fill=COLORS[roof])
        draw.rectangle((237, 200, 323, 310), fill=COLORS[door])
        draw.ellipse((24, 25, 113, 114), fill=COLORS[circle])
        yield Case('scene', f'house-{i}', 'What color is the door of the house? One lowercase color word.',
                   door, png(scene))


def color_fixtures(directory):
    yield from color_patterns()
    for name, (_, question, label) in COLOR_PHOTOS.items():
        raw = photo(directory / name)
        choices = ' Choose red, green or blue. One lowercase word.'
        yield Case('natural', name, question + choices, label, raw)
        if name == 'cornflower.jpg':
            yield Case('natural', 'grass', 'What color is the surrounding grass?' + choices, 'green', raw)


def fixtures(directory):
    from PIL import Image, ImageDraw, ImageFont

    def canvas():
        img = Image.new('RGB', (560, 392), 'white')
        return img, ImageDraw.Draw(img)

    yield from solids()
    for shape in ('circle', 'triangle', 'square'):
        img, draw = canvas()
        if shape == 'triangle':
            draw.polygon([(280, 60), (145, 320), (415, 320)], fill='black')
        elif shape == 'circle':
            draw.ellipse((150, 66, 410, 326), fill='black')
        else:
            draw.rectangle((150, 66, 410, 326), fill='black')
        yield Case('shape', shape, 'Name the black shape. One lowercase word.', shape, png(img))

    for count in (3, 5, 8):
        img, draw = canvas()
        for x, y in [(75, 100), (335, 260), (420, 60), (160, 300), (253, 140), (63, 230), (470, 290), (177, 80)][:count]:
            draw.ellipse((x - 24, y - 24, x + 24, y + 24), fill='black')
        yield Case('count', str(count), 'How many black circles are present? Reply with a single digit.', str(count), png(img))

    for direction, x, y in [('above', 280, 60), ('left', 85, 196), ('right', 475, 196), ('below', 280, 332)]:
        img, draw = canvas()
        draw.rectangle((235, 151, 325, 241), fill='black')
        draw.ellipse((x - 32, y - 32, x + 32, y + 32), fill='red')
        yield Case('spatial', direction, 'Where is the circle relative to the square? Reply left, right, above or below.', direction, png(img))

    for code in ('KITE-582', 'R9V3X6', '702491'):
        img, draw = canvas()
        draw.text((280, 196), code, anchor='mm', font=ImageFont.load_default(62), fill='black')
        yield Case('ocr', code, 'Transcribe the text exactly. Return only the text.', code, png(img))

    font = ImageFont.load_default(24)
    for field, value in [('Owner', 'Mira'), ('Tickets', '47'), ('Status', 'Paused')]:
        img, draw = canvas()
        draw.rectangle((0, 0, 560, 65), fill='#182c47')
        draw.text((26, 19), 'Projects', font=font, fill='white')
        for row, data in enumerate([('Project', 'Owner', 'Tickets', 'Status'), ('Birch', 'Pavel', '23', 'Open'),
                                    ('Cedar', 'Mira', '47', 'Paused'), ('Maple', 'Jo', '19', 'Done')]):
            y = 90 + row * 65
            draw.line((20, y + 44, 540, y + 44), fill='#ddd')
            for col, cell in enumerate(data):
                draw.text((24 + col * 133, y), cell, font=font, fill='#203247')
        yield Case('screenshot', field, f'In the Cedar row, what is the {field} value? Copy only the cell text.', value, png(img))

    for name, (_, question, label) in PHOTOS.items():
        yield Case('photo', name, question + ' One lowercase word.', label, photo(directory / name))


def read_counters(text):
    values = {}
    for line in text.splitlines():
        if line.startswith(('flare_speculative_draft_tokens ', 'flare_total_kv_tokens ',
                            'flare_speculative_drafts_total{', 'flare_sampling_parameter_clamped_total{')):
            k, v = line.rsplit(' ', 1)
            values[k] = int(v)
    if not {'flare_speculative_draft_tokens', 'flare_total_kv_tokens'} <= values.keys():
        raise ValueError('server did not report the loaded context and MTP limits')
    for key in ('top_k', 'temperature'):
        if f'flare_sampling_parameter_clamped_total{{parameter="{key}"}}' not in values:
            raise ValueError(f'server did not report {key} clamps')
    return dict(depth=values['flare_speculative_draft_tokens'], context=values['flare_total_kv_tokens'],
                clamps=sum(v for k, v in values.items() if k.startswith('flare_sampling_parameter_clamped_total{')),
                offered=sum(v for k, v in values.items() if 'outcome="offered"' in k),
                accepted=sum(v for k, v in values.items() if 'outcome="accepted"' in k))


def counters():
    conn = http.client.HTTPConnection('127.0.0.1', 8888, timeout=10)
    try:
        conn.request('GET', '/metrics')
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'metrics: HTTP {response.status}')
        return read_counters(response.read().decode())
    finally:
        conn.close()


def grade(answer, expected, finish, image_tokens):
    if finish != 'stop' or not answer:
        return 'incomplete'
    if not image_tokens:
        return 'no-image'
    if answer == expected:
        return 'exact'
    if answer.rstrip('.').casefold() == expected.casefold():
        return 'format'
    return 'wrong'


def check_sampling(metadata, temperature, top_k):
    for key, value in [('temperature', temperature), ('top_k', top_k)]:
        bounds = metadata['sampling_ranges'].get(key)
        default = metadata['sampling_defaults'][key]
        if bounds is None:
            valid = value == default
        else:
            # Flare publishes the inclusive temperature bounds at FP32 precision.
            if key == 'temperature' and 0 < value <= 3.4028235e38:
                value = struct.unpack('f', struct.pack('f', value))[0]
            valid = bounds['min'] <= value <= bounds['max']
        if not valid:
            raise ValueError(f'{key}={value} would be clamped by this core')


def expected_image_tokens(case):
    from PIL import Image

    with Image.open(io.BytesIO(case.image)) as im:
        ratio = max(im.width / 1540, im.height / 1540)
        w, h = ((max(1, round(im.width / ratio)), max(1, round(im.height / ratio)))
                if ratio > 1 else im.size)
    return math.ceil(w / 28) * math.ceil(h / 28)


def ask(case, model, seed, salt, replay, temperature, top_k, max_tokens):
    mime = 'jpeg' if case.image.startswith(b'\xff\xd8') else 'png'
    expected_tokens = expected_image_tokens(case)
    url = f'data:image/{mime};base64,' + base64.b64encode(case.image).decode('ascii')
    parts = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': case.prompt}]
    with qualify.client.using_key(''):
        r = qualify.client.chat([{'role': 'user', 'content': parts}], model=model, seed=seed,
                                stream=True, reasoning_effort='low', temperature=temperature, top_k=top_k, max_tokens=max_tokens,
                                chat_template_kwargs={}, timeout=90, cache_salt=salt)
    images = r.usage.get('prompt_tokens_details', {}).get('multimodal_tokens', {}).get('image', 0)
    answer = r.content.strip()
    if images != expected_tokens:
        raise RuntimeError(f'{case.category}/{case.name}: expected {expected_tokens} image tokens, got {images}')
    return dict(category=case.category, name=case.name, seed=seed, replay=replay,
                sha256=hashlib.sha256(case.image).hexdigest(), expected=case.expected, answer=answer[:200],
                grade=grade(answer, case.expected, r.finish_reason, images), finish=r.finish_reason,
                prompt=r.prompt_tokens, image_tokens=images, cached=r.cached_tokens, generated=r.completion_tokens)


def emit(**record):
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    suites = {'vision': fixtures, 'colors': color_fixtures, 'palette': palette_fixtures}
    parser.add_argument('--photos', type=Path, required=True, help='directory containing the selected image fixtures')
    parser.add_argument('--suite', choices=suites, default='vision')
    parser.add_argument('--case', help='restrict to a single category/name, e.g. intensity/red-64')
    parser.add_argument('--max-tokens', type=int, default=384, help='shared reasoning and answer budget per request')
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument('--temperature', type=float, default=1.0)
    sampling.add_argument('--greedy', action='store_true', help='request top_k=1, not temperature zero')
    parser.add_argument('--depth', type=int, required=True, help='expected live maximum MTP draft tokens')
    parser.add_argument('--seeds', type=int, default=5, help='number of seeds starting at zero')
    args = parser.parse_args()
    if args.seeds < 1 or args.max_tokens < 1:
        parser.error('--seeds and --max-tokens must be positive')
    try:
        cases = list(suites[args.suite](args.photos))
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    if args.case:
        cases = [case for case in cases if f'{case.category}/{case.name}' == args.case]
        if not cases:
            parser.error(f'unknown case: {args.case}')
    qualify.client.API_URL = 'http://127.0.0.1:8888'
    info = qualify.api('/v1/models')['data'][0]
    model = info['id']
    top_k = 1 if args.greedy else -1
    try:
        check_sampling(info['flare'], args.temperature, top_k)
    except ValueError as exc:
        parser.error(str(exc))
    before = counters()
    if before['depth'] != args.depth:
        parser.error(f'unexpected draft limit: {before["depth"]}')
    emit(event='start', model=model, seeds=args.seeds, cases=len(cases), suite=args.suite,
         temperature=args.temperature, top_k=top_k, max_tokens=args.max_tokens, **before)
    scores = {'fresh': Counter(), 'replay': Counter()}
    failures = 0
    for seed in range(args.seeds):
        ordered = cases.copy()
        random.Random(seed).shuffle(ordered)
        for case in ordered:
            salt = secrets.token_hex(16)
            repeat = case.name == 'blue' and case.category in ('open', 'mixed-wording')
            for index in range(2 if repeat else 1):
                result = ask(case, model, seed, salt, bool(index), args.temperature, top_k, args.max_tokens)
                emit(**result)
                scores['replay' if index else 'fresh'][result['grade']] += 1
                failures += (result['grade'] in ('incomplete', 'no-image') or
                             result['cached'] is None or (result['cached'] > 0) != bool(index))
    after = counters()
    offered, accepted = (after[k] - before[k] for k in ('offered', 'accepted'))
    if after['clamps'] != before['clamps']:
        raise RuntimeError('server reported clamped sampling parameters during benchmark')
    if (after['depth'] != args.depth or after['context'] != before['context'] or
            not 0 <= accepted <= offered or bool(offered) != bool(args.depth)):
        raise RuntimeError('profile changed or speculation counters do not match the requested arm')
    emit(event='end', offered=offered, accepted=accepted, failures=failures, scores=scores)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
