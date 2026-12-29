import io
from importlib.util import find_spec
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_bench as bench


class VisionBenchTests(unittest.TestCase):
    def test_exact_answer_is_distinct_from_formatting(self):
        self.assertEqual(bench.grade('Blue.', 'blue', 'stop', 100), 'format')
        self.assertEqual(bench.grade('navy', 'blue', 'stop', 100), 'wrong')
        self.assertEqual(bench.grade('not blue', 'blue', 'stop', 100), 'wrong')
        self.assertEqual(bench.grade('7', '7', 'length', 100), 'incomplete')
        self.assertEqual(bench.grade('blue', 'blue', 'stop', 0), 'no-image')
        self.assertEqual(bench.grade('blue', 'blue', 'stop', 100), 'exact')

    def test_do_not_send_substituted_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coffee.png'
            path.write_bytes(b'not the reference photo')
            with self.assertRaisesRegex(ValueError, 'coffee.png'):
                bench.photo(path)

    @unittest.skipUnless(find_spec('PIL'), 'PNG validation needs Pillow')
    def test_merged_tokens_use_28_pixel_blocks(self):
        from PIL import Image

        for size, expected in [((420, 140), 75), ((256, 256), 100), ((3080, 1540), 1540), ((1, 15400), 55)]:
            with self.subTest(size=size):
                image = bench.png(Image.new('RGB', size, 'blue'))
                case = bench.Case('size', str(size), bench.OPEN, 'blue', image)
                self.assertEqual(bench.expected_image_tokens(case), expected)

    def test_reject_unavailable_sampling_instead_of_measuring_the_default(self):
        meta = {'sampling_defaults': {'temperature': 1.0, 'top_k': -1},
                'sampling_ranges': {'temperature': None, 'top_k': None}}
        bench.check_sampling(meta, 1.0, -1)
        for temp, top_k in [(0.2, -1), (1.0, 1)]:
            with self.assertRaises(ValueError):
                bench.check_sampling(meta, temp, top_k)
        meta['sampling_ranges'] = {'temperature': {'min': 0.1, 'max': 1.0},
                                   'top_k': {'min': -1, 'max': 1}}
        bench.check_sampling(meta, 0.2, -1)
        meta['sampling_ranges']['temperature']['min'] = 0.10000000149011612
        bench.check_sampling(meta, 0.1, -1)
        bench.check_sampling(meta, 1.0, 1)
        for temp in [0.0, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                bench.check_sampling(meta, temp, -1)

    @unittest.skipUnless(find_spec('PIL'), 'color fixture generation needs Pillow')
    def test_color_labels_match_rendered_pixels(self):
        from PIL import Image
        cases = list(bench.color_patterns())
        for case in cases:
            im = Image.open(io.BytesIO(case.image)).convert('RGB')
            if case.category == 'gradient':
                end = 0 if 'left' in case.prompt else im.width - 1
                self.assertEqual(im.getpixel((end, 0)), bench.COLORS[case.expected])
            elif case.category == 'swatch':
                x = ('left', 'middle', 'right').index(case.expected)
                self.assertEqual(im.getpixel((x * 140 + 70, 70)), (0, 0, 255))
        for name, rgb in bench.COLORS.items():
            shades = [Image.open(io.BytesIO(c.image)).getpixel((0, 0)) for c in cases
                      if c.category == 'intensity' and c.expected == name]
            self.assertEqual(shades, [tuple(n if x else 0 for x in rgb) for n in (64, 128, 192, 255)])

    @unittest.skipUnless(find_spec('PIL'), 'PNG validation needs Pillow')
    def test_palette_rejects_alpha_profiles_and_wrong_channel(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for mode, rgb, options in [('RGB', (0, 0, 255), {}), ('RGBA', (255, 0, 0, 255), {}),
                                       ('RGB', (255, 0, 0), {'icc_profile': b'profile'})]:
                Image.new(mode, (224, 224), rgb).save(directory / 'red-224.png', **options)
                with self.assertRaisesRegex(ValueError, 'red-224.png'):
                    next(bench.palette_fixtures(directory))

    def test_missing_draft_counters_are_not_zero(self):
        with self.assertRaises(ValueError):
            bench.read_counters('flare_total_kv_tokens 262144\n')
        limits = 'flare_speculative_draft_tokens 0\nflare_total_kv_tokens 262144\n'
        with self.assertRaisesRegex(ValueError, 'clamps'):
            bench.read_counters(limits)
        stats = bench.read_counters(limits + 'flare_sampling_parameter_clamped_total{parameter="top_k"} 2\n'
                                    'flare_sampling_parameter_clamped_total{parameter="temperature"} 4\n')
        self.assertEqual(stats['clamps'], 6)
        self.assertEqual(stats['depth'], 0)
