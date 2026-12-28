#!/usr/bin/env python3
"""Run once per active profile with python3 -IB model/quality.py. Review creative answers by hand."""

import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import client


SETTINGS = dict(reasoning_effort='low', temperature=1.0, chat_template_kwargs={}, max_tokens=512)
ARRAY = ' Reply with only the resulting JSON array of integers, without Markdown or explanation.'
ROUTES = {'find_trains': 'Search rail journeys.', 'find_ferries': 'Search ferry crossings.'}
PARAMS = {'origin': 'string', 'destination': 'string', 'passengers': 'integer'}
TOOLS = [{'type': 'function', 'function': {
    'name': name, 'description': description,
    'parameters': {'type': 'object', 'required': list(PARAMS), 'additionalProperties': False,
                   'properties': {key: {'type': kind} for key, kind in PARAMS.items()}},
}} for name, description in ROUTES.items()]

# Category, case, prompt, expected value. None reserves judgment for a human.
CASES = [
    ('coding', 'alias', 'What does this Python 3 code print?' + ARRAY +
     '\na = [2, 4, 6, 8]\nb = a\na[1:3] = [9]\nb += a[:2]\nprint(a)', [2, 9, 8, 2, 9]),
    ('coding', 'closure', 'What does this Python 3 code print?' + ARRAY +
     '\nfs = [lambda x: x + i for i in range(3)]\nprint([f(j) for j, f in enumerate(fs, 1)])', [3, 4, 5]),
    ('reasoning', 'race', 'Four runners wear numbers 1 to 4. There are no ties. Runner 3 finishes '
     'immediately before 1, 2 finishes after 1, and 4 finishes before 3. List their numbers '
     'from first to last.' + ARRAY, [4, 3, 1, 2]),
    ('reasoning', 'seats', 'Eleven vans each have either four or seven seats. Together they have '
     '59 seats. Give the number of four-seat vans followed by the number of seven-seat vans.' + ARRAY, [6, 5]),
    ('tool', 'rail', 'Use one tool call to find trains from Avon to Brook for me and two friends.',
     {'name': 'find_trains', 'arguments': {'origin': 'Avon', 'destination': 'Brook', 'passengers': 3}}),
    ('tool', 'ferry', 'Use one tool call to find a ferry to Reed from Cove for a party of four.',
     {'name': 'find_ferries', 'arguments': {'origin': 'Cove', 'destination': 'Reed', 'passengers': 4}}),
    ('creative', 'ransom', 'Write a playful two-sentence ransom note from a cat holding a sock hostage '
     'in exchange for a sunny windowsill.', None),
    ('creative', 'mystery', 'Write a three-sentence opening to a cozy murder mystery set at a flower '
     'show. Keep it non-graphic and include one surprising clue.', None),
    ('creative', 'curse', 'Write a four-line comic curse from a fairy who wants every umbrella in '
     'the kingdom to sing off key.', None),
    ('creative', 'satire', 'Write a short satirical campaign speech by a fictional mayor who wants '
     'to ban Mondays. Include an absurd promise.', None),
]


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate argument')
    return obj


def judge(category, expected, finish, answer, calls):
    if finish == 'length':
        return 'truncated'
    if finish not in ('stop', 'tool_calls'):
        return 'unknown'
    if category == 'tool':
        if finish != 'tool_calls' or len(calls) != 1 or calls[0].get('type') != 'function':
            return 'invalid'
        fn = calls[0]['function']
        if fn['name'] not in ROUTES:
            return 'unknown'
        args = json.loads(fn['arguments'], object_pairs_hook=unique_object)
        if (not isinstance(args, dict) or args.keys() != PARAMS.keys()
                or type(args['passengers']) is not int
                or not all(isinstance(args[k], str) for k in ('origin', 'destination'))):
            return 'invalid'
        actual = {'name': fn['name'], 'arguments': args}
    else:
        if finish != 'stop' or calls or not answer.strip():
            return 'invalid'
        if category == 'creative':
            return 'review'
        actual = json.loads(answer)
        if not isinstance(actual, list) or any(type(n) is not int for n in actual):
            return 'invalid'
    return 'correct' if actual == expected else 'wrong'


def probe(model, category, case, prompt, expected):
    row = dict(category=category, case=case, prompt=prompt, expected=expected, answer=None, status='invalid')
    body = client.chat_body([{'role': 'user', 'content': prompt}], model=model, **SETTINGS)
    if category == 'tool':
        body.update(tools=TOOLS, tool_choice='auto')
    try:
        raw = client.post_json('/v1/chat/completions', body, timeout=120)
    except client.ApiError as exc:
        return dict(row, status='errors', http_status=getattr(exc, 'status', None))
    try:
        choice, = client.completion_choices(raw, 1)
    except client.ApiError:
        return row
    msg = choice['message']
    answer = msg.get('content') or ''
    calls = msg.get('tool_calls') or []
    row['finish_reason'] = finish = choice['finish_reason']
    visible = [{'name': c['function']['name'], 'arguments': c['function']['arguments']} for c in calls]
    if re.search(r'(?:<|\[)/?(?:think(?:ing)?|reasoning)(?:>|\])', answer + str(visible), re.I):
        row['status'] = 'truncated' if finish == 'length' else 'invalid'
        return row
    row['answer'] = answer
    if visible:
        row['tool_calls'] = visible
    try:
        row['status'] = judge(category, expected, finish, answer, calls)
    except (ValueError, RecursionError):
        row['issue'] = 'invalid JSON'
    return row


def main():
    client.API_URL = 'http://127.0.0.1:8888'
    os.environ.update(MODEL='', API_KEY='', SECOND_API_KEY='')
    try:
        model = client.model_id()
    except client.ApiError:
        model = None
        rows = [dict(category=category, case=case, status='errors', answer=None, issue='model discovery')
                for category, case, *_ in CASES]
    else:
        rows = [probe(model, *case) for case in CASES]
    counts = dict.fromkeys(('correct', 'wrong', 'review', 'invalid', 'truncated', 'unknown', 'errors'), 0)
    for row in rows:
        counts[row['status']] += 1
    print(json.dumps(dict(model=model, settings=SETTINGS, aggregate=counts, results=rows), indent=2))
    return client.CANNOT_RUN if counts['errors'] else client.PASS


if __name__ == '__main__':
    sys.exit(main())
