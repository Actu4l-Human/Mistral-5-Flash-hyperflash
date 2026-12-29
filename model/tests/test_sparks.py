import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class SparkLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.env = {'HOME': str(self.home), 'PATH': '/usr/bin:/bin', 'STACK_NO_DOTENV': '1',
                    'STATE_DIR': str(self.home / 'state'), 'FLARE_CLUSTER': 'pair',
                    'FLARE_PROFILE': 'unbound', 'FLARE_VERSION': '0.8.0',
                    'HF_HUB_OFFLINE': '1', 'PARALLEL': '1', 'CONTEXT': '8192',
                    'FLARE_CORE': '', 'FLARE_BIN': '', 'PREPARE': 'auto'}

    def launch(self, *args, **settings):
        return subprocess.run(['./start.sh', *args], cwd=ROOT, text=True, capture_output=True,
                              env=self.env | settings)

    def test_preview_does_not_need_an_agent_or_download_weights(self):
        result = self.launch('--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        for arg in ('Mixtral104/', 'orbit prepare', 'mistral5-flash-unbound', '--gpu 0',
                    '--no-mtp', '--language-model-only', '--expert-scale-compression csf',
                    'orbit run', '--cluster pair', '--tensor-parallel 2', '--max-concurrency 1',
                    '--kv-cache-limit 8192', '--host 127.0.0.1', '--verify-weights'):
            self.assertIn(arg, result.stdout)
        self.assertNotIn('--tensor-parallel 1', result.stdout)
        self.assertFalse((self.home / 'state').exists())

    def test_control_and_unbound_use_separate_core_markers(self):
        result = self.launch('--dry-run', FLARE_PROFILE='control')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('TTGAI/', result.stdout)
        self.assertIn('mistral5-flash-pruned-mxfp4', result.stdout)
        self.assertNotIn('Mixtral104/', result.stdout)
        self.assertNotIn('core-unbound-', result.stdout)

    def test_cli_parallel_override_uses_same_marker_for_export_and_start(self):
        for settings, alias, suffix in (
            ({}, 'mistral5-flash-unbound', '-p2-c512.path'),
            (dict(FLARE_PROFILE='control', ORDERED_DSA='0'), 'mistral5-flash-pruned-mxfp4', '-p2-c512.path'),
            (dict(ORDERED_DSA='1'), 'mistral5-flash-unbound-ordered-v2', '-p2-c512-ordered-dsa-v2.path'),
            (dict(FLARE_PROFILE='control', ORDERED_DSA='1', COMPILE_FORWARDS='0', PACK_LM_HEAD='1'),
             'mistral5-flash-pruned-mxfp4-ordered-v2', '-p2-c512-no-compile-bf12-ordered-dsa-v2.path'),
        ):
            with self.subTest(settings=settings):
                trial = self.launch('--dry-run', '--parallel', '2', **settings)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn(f'orbit prepare {alias} ', trial.stdout)
                lines = trial.stdout.splitlines()
                marker = next(line.split(' in ')[-1] for line in lines if 'Would record' in line)
                self.assertTrue(marker.endswith(suffix), marker)
                self.assertIn(marker, next(line for line in lines if 'orbit run' in line))

    def test_ordered_vision_mtp_uses_v2_core_for_export_and_start(self):
        for profile, alias in (('unbound', 'mistral5-flash-unbound-ordered-v2'),
                               ('control', 'mistral5-flash-pruned-mxfp4-ordered-v2')):
            for compile_forwards, option, suffix in (
                ('0', '--no-compile', 'mtp3-v1-p2-c4096-no-compile-ordered-dsa-v2.path'),
                ('1', '--compile-workers 1', 'mtp3-v1-p2-c4096-ordered-dsa-v2.path'),
            ):
                with self.subTest(profile=profile, compile_forwards=compile_forwards):
                    trial = self.launch('--dry-run', '--parallel', '2', FLARE_PROFILE=profile,
                                        ORDERED_DSA='1', VISION='1', MTP_DRAFT_TOKENS='3',
                                        COMPILE_FORWARDS=compile_forwards)
                    self.assertEqual(trial.returncode, 0, trial.stderr)
                    lines = trial.stdout.splitlines()
                    export = next(line for line in lines if 'orbit prepare' in line)
                    self.assertIn(f'orbit prepare {alias} ', export)
                    self.assertIn(option, export)
                    self.assertIn('--mtp-draft-tokens 3 --include-no-mtp', export)
                    self.assertIn('--image-concurrency 1', export)
                    marker = next(line.split(' in ')[-1] for line in lines if 'Would record' in line)
                    self.assertIn(f'core-{profile}-', marker)
                    self.assertTrue(marker.endswith(suffix), marker)
                    self.assertIn(marker, next(line for line in lines if 'orbit run' in line))

    def test_combined_export_admits_planner_headroom_without_raising_load_floor(self):
        plan = ('source ./scripts/config.sh start; source ./model/prepare.sh; '
                'echo "$ORBIT_MIN_AVAILABLE_GIB"; hub="$HF_CACHE/hub"; model_export_plan; '
                'printenv ORBIT_MIN_AVAILABLE_GIB')
        combined = dict(PARALLEL='2', VISION='1', MTP_DRAFT_TOKENS='3', PREFILL_CHUNK_SIZE='3136',
                        COMPILE_FORWARDS='0', PACK_LM_HEAD='1')
        for settings, floors in ((combined, [106, 108]), (combined | {'FLASH_EXPERIMENT': 'short-v1'}, [106, 108]),
                                 (combined | {'MTP_DRAFT_TOKENS': '0'}, [104, 104]), ({}, [104, 104])):
            with self.subTest(settings=settings):
                result = subprocess.check_output(['bash', '-euc', plan], cwd=ROOT, text=True,
                                                 env=self.env | settings)
                self.assertEqual([int(value) for value in result.splitlines()], floors)

    def test_ordered_dsa_uses_separate_exporter_and_kernel_cache(self):
        plan = ('source ./scripts/config.sh start; source ./model/prepare.sh; '
                'echo "$exporter_component"; model_kernel_cache')
        for settings, exporter, cache in (
            ({}, 'exporter-0.8.0-default', 'kernels-080-tp2'),
            (dict(ORDERED_DSA='0'), 'exporter-0.8.0-default', 'kernels-080-tp2'),
            (dict(ORDERED_DSA='1'), 'exporter-0.8.0-ordered-v2', 'kernels-080-tp2-ordered-v2'),
        ):
            with self.subTest(settings=settings):
                result = subprocess.check_output(['bash', '-euc', plan], cwd=ROOT, text=True,
                                                 env=self.env | settings)
                self.assertEqual(result.splitlines(), [exporter, cache])

    def test_experimental_exports_cannot_reuse_another_recipe_or_core(self):
        plan = ('source ./scripts/config.sh start; source ./model/prepare.sh; '
                'echo "$exporter_component"; model_kernel_cache')
        for variant in ('moe-v1', 'state-v1', 'short-v1', 'embed-v1', 'mx-v1'):
            settings = dict(FLASH_EXPERIMENT=variant, MTP_DRAFT_TOKENS='3', VISION='1',
                            COMPILE_FORWARDS='0', PACK_LM_HEAD='1', PREFILL_CHUNK_SIZE='3136')
            with self.subTest(variant=variant):
                result = subprocess.check_output(['bash', '-euc', plan], cwd=ROOT, text=True,
                                                 env=self.env | settings)
                self.assertEqual(result.splitlines(), [f'exporter-0.8.0-{variant}', f'kernels-080-tp2-{variant}'])
                for profile, alias in (('control', 'mistral5-flash-pruned-mxfp4'), ('unbound', 'mistral5-flash-unbound')):
                    trial = self.launch('--dry-run', '--parallel', '2', FLARE_PROFILE=profile, **settings)
                    self.assertEqual(trial.returncode, 0, trial.stderr)
                    self.assertIn(f'orbit prepare {alias}-{variant} ', trial.stdout)
                    lines = trial.stdout.splitlines()
                    marker = next(line.split(' in ')[-1] for line in lines if 'Would record' in line)
                    self.assertTrue(marker.endswith(f'mtp3-v1-p2-c3136-no-compile-bf12-{variant}.path'), marker)
                    self.assertIn(marker, next(line for line in lines if 'orbit run' in line))

    def test_experiment_rejects_mixed_or_ambiguous_core_selection(self):
        for settings in (dict(FLASH_EXPERIMENT='moe-v1,mx-v1'), dict(FLASH_EXPERIMENT='unknown'),
                         dict(FLASH_EXPERIMENT='short-v1', ORDERED_DSA='1'),
                         dict(FLASH_EXPERIMENT='state-v1', FLARE_CORE='/trusted/unmodified.safetensors')):
            with self.subTest(settings=settings):
                result = self.launch('--dry-run', **settings)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('orbit prepare', result.stdout)
                self.assertNotIn('orbit run', result.stdout)

        trial = self.launch('--dry-run', '--core', '/trusted/baseline.safetensors', FLASH_EXPERIMENT='short-v1')
        self.assertNotEqual(trial.returncode, 0)
        self.assertIn('omit --core', trial.stderr)

    def test_direct_capture_never_reuses_compiled_profile(self):
        settings = dict(MTP_DRAFT_TOKENS='3', VISION='1', PARALLEL='2')
        direct = self.launch('--dry-run', COMPILE_FORWARDS='0', **settings)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        self.assertIn('--no-compile --mtp-draft-tokens 3', direct.stdout)
        self.assertNotIn('--compile-workers', direct.stdout)
        self.assertIn('mtp3-v1-p2-c4096-no-compile.path', direct.stdout)
        compiled = self.launch('--dry-run', **settings)
        self.assertIn('mtp3-v1-p2-c4096.path', compiled.stdout)
        self.assertNotIn('--no-compile', compiled.stdout)
        self.assertNotEqual(self.launch('--dry-run', COMPILE_FORWARDS='bad').returncode, 0)
        small = self.launch('--dry-run', COMPILE_FORWARDS='0', PACK_LM_HEAD='1',
                            PREFILL_CHUNK_SIZE='3136', **settings)
        self.assertEqual(small.returncode, 0, small.stderr)
        self.assertIn('--lm-head-quantization bf12', small.stdout)
        self.assertIn('mtp3-v1-p2-c3136-no-compile-bf12.path', small.stdout)
        self.assertNotIn('--lm-head-quantization', direct.stdout)
        self.assertNotEqual(self.launch('--dry-run', PACK_LM_HEAD='bad').returncode, 0)

    def test_distinct_export_capacity_and_load_time_depth(self):
        trial = self.launch('--dry-run', MTP_DRAFT_TOKENS='5', ORBIT_DRAFT_LIMIT='3',
                            PARALLEL='2', VISION='1')
        self.assertEqual(trial.returncode, 0, trial.stderr)
        export = next(s for s in trial.stdout.splitlines() if 'orbit prepare' in s)
        serve = next(s for s in trial.stdout.splitlines() if 'orbit run' in s)
        self.assertIn('--mtp-draft-tokens 5 --include-no-mtp', export)
        self.assertIn('--image-concurrency 1', export)
        self.assertIn('--prefill-chunk-size 4096', export)
        self.assertIn('mtp5-v1-p2-c4096.path', trial.stdout)
        self.assertIn('--mtp-draft-tokens 3', serve)
        self.assertNotIn('--mtp-draft-tokens 5', serve)
        for setting in ({'ORBIT_DRAFT_LIMIT': '3'}, {'PREFILL_CHUNK_SIZE': '123'},
                        {'PREFILL_CHUNK_SIZE': '1024', 'VISION': '1'}):
            self.assertNotEqual(self.launch('--dry-run', **setting).returncode, 0)

    def test_prepared_core_skips_export_but_requires_tp2_verification(self):
        result = self.launch('--dry-run', '--core', '/trusted/core.safetensors', '--parallel', '2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('orbit prepare', result.stdout)
        self.assertIn('inspect /trusted/core.safetensors --tensor-parallel 2', result.stdout)
        self.assertIn('--max-concurrency 2', result.stdout)

    def test_invalid_settings_fail_before_preparation(self):
        for settings in ({'FLARE_VERSION': '0.7.11'}, {'FLARE_PROFILE': 'other'}, {'ORDERED_DSA': '2'},
                         {'FLARE_CLUSTER': '--help'}, {'HOST': '0.0.0.0'}, {'PREPARE': '0'}):
            with self.subTest(settings=settings):
                result = self.launch('--dry-run', **settings)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('orbit prepare', result.stdout)

    def test_restricted_restart_cannot_stop_a_reclaim_dependent_group(self):
        state = Path(self.env['STATE_DIR'])
        state.mkdir(mode=0o700)
        record = state / 'service.json'
        record.write_text('{}')

        def restricted(*args, peer='peer'):
            return subprocess.run(['setpriv', '--no-new-privs', './start.sh', *args], cwd=ROOT,
                                  text=True, capture_output=True, env=self.env | {'ORBIT_RECLAIM_PEER': peer})

        blocked = restricted('restart')
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn('NoNewPrivs', blocked.stderr)
        self.assertFalse((state / 'prepare.lock').exists())
        self.assertEqual(record.read_text(), '{}')
        preview = restricted('restart', '--dry-run')
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn('orbit run', preview.stdout)
        for allowed in (restricted(), restricted('restart', peer='')):
            self.assertIn('orbit.toml', allowed.stderr)

    def test_unpaired_and_wrong_size_clusters_fail_before_install(self):
        path = self.home / '.config/flare/orbit.toml'
        path.parent.mkdir(parents=True)
        for nodes in (None, ['local'], ['local', 'local'], ['local', 'peer', 'third']):
            with self.subTest(nodes=nodes):
                if nodes:
                    path.write_text(f'[cluster.pair]\nnodes = {nodes!r}\n')
                result = self.launch()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('orbit.toml', result.stderr)
                self.assertNotIn('Downloading', result.stdout)
