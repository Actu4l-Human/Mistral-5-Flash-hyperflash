import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import text_bench as bench


class TextBenchTests(unittest.TestCase):
    def test_reuse_requires_actual_cache_hits_and_fresh_control(self):
        self.assertTrue(bench.cache_ok(147, 103, history=103))
        self.assertFalse(bench.cache_ok(3423, 13, history=3379))
        self.assertFalse(bench.cache_ok(3423, 3378, history=3379))
        self.assertFalse(bench.cache_ok(4000, 0, history=3900))
        self.assertFalse(bench.cache_ok(4000, 4500, history=3900))
        self.assertFalse(bench.cache_ok(4000, 1000))
        self.assertFalse(bench.cache_ok(4000, None))
        self.assertFalse(bench.cache_ok(0, 0))

    def test_pair_throughput_uses_elapsed_span_not_sum_of_stream_rates(self):
        rows = [dict(start=3, end=7, first=4, last=6, visible=2, generated=30, status='correct'),
                dict(start=4, end=8, first=5, last=8, generated=20, status='correct')]
        self.assertEqual(bench.pair_stats(rows), dict(seconds=5, tokens_s=10, overlap=True, correct=2,
                                                      code_ttft_s=1, code_visible_s=2, tool_done_s=5))
        rows[1].update(first=6, status='truncated')
        self.assertEqual(bench.pair_stats(rows), dict(seconds=5, tokens_s=None, overlap=False, correct=1,
                                                      code_ttft_s=1, code_visible_s=2, tool_done_s=5))

    def test_reject_different_server_work_even_with_the_right_request_count(self):
        rows = [dict(prompt=3423, cached=3379, offered=20, accepted=15),
                dict(prompt=76, cached=0, offered=24, accepted=16)]
        totals = dict(computed=120, offered=44, accepted=31)
        for bad in (dict(computed=3499), dict(offered=45), dict(accepted=30)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.check_work(totals | bad, rows)
        with self.assertRaises(ValueError):
            bench.check_work(totals, [rows[0] | dict(cached=None), rows[1]])

    def test_deferred_tool_time_includes_the_wait_before_submission(self):
        rows = [dict(start=2, end=5, first=2.3, last=4.9, visible=1.5, generated=60, status='correct'),
                dict(start=2.4, end=4, first=3, last=3.8, generated=30, status='correct')]
        stats = bench.pair_stats(rows)
        self.assertEqual(stats['tool_done_s'], 2)
        self.assertAlmostEqual(stats['code_ttft_s'], 0.3)
        self.assertEqual(stats['tokens_s'], 30)
        rows[1]['start'] = 1.9
        self.assertAlmostEqual(bench.pair_stats(rows)['code_visible_s'], 1.6)
        rows[0]['visible'] = None
        self.assertIsNone(bench.pair_stats(rows)['code_visible_s'])

    def test_reject_duplicate_arguments_and_incorrect_tool(self):
        case = next(c for c in bench.quality.CASES if c[1] == 'rail')
        r = bench.client.Reply()
        r.finish_reason = 'tool_calls'
        args = '"origin":"Avon","destination":"Brook","passengers":3'
        r.tool_calls = [dict(name='find_trains', arguments='{' + args + '}')]
        self.assertEqual(bench.grade(r, case), 'correct')
        r.tool_calls[0]['arguments'] = '{"passengers":5,' + args + '}'
        self.assertEqual(bench.grade(r, case), 'invalid')
        r.tool_calls[0].update(name='find_ferries', arguments='{' + args + '}')
        self.assertEqual(bench.grade(r, case), 'wrong')

    def test_reject_unrelated_traffic_reset_and_clamps(self):
        initial = dict(depth=3, context=8192, requests=20, rounds=100, offered=300, accepted=201,
                       clamps=0, computed=4000, gpu_ns=500, emitted=301)
        final = dict(initial, requests=22, rounds=120, offered=360, accepted=236, computed=4050,
                     gpu_ns=530, emitted=356)
        self.assertEqual(bench.interval(initial, final, 2)['accepted'], 35)
        for bad in [dict(requests=23), dict(accepted=300), dict(rounds=30), dict(depth=2),
                    dict(clamps=1), dict(context=4096), dict(offered=300, accepted=201)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.interval(initial, final | bad, 2)
