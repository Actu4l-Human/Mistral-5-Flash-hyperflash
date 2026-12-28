"""Exercise a generated starter without the operator's .env or service state."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import stack

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / 'model/checkpoint.json').is_file(), 'requires the starter checkpoint')
class StarterLaunchTests(unittest.TestCase):
    def test_dry_run_prepares_the_configured_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ('start.sh', 'scripts/config.sh', 'scripts/prepare.sh',
                         'tools/service.py', 'tools/orbit_service.py', 'tools/stack.py', 'tools/checkpoint.py',
                         'tools/client.py', 'tools/request_policy.py', 'tools/hyperflare_ready.py',
                         'model/config.sh', 'model/prepare.sh', 'model/launch.py',
                         'model/stack.json', 'model/env-keys.txt', 'model/checkpoint.json'):
                (root / path).parent.mkdir(exist_ok=True)
                shutil.copy2(ROOT / path, root / path)
            result = subprocess.run(
                ['./start.sh', '--dry-run'], cwd=root,
                env={'HOME': str(root / 'home'), 'PATH': '/usr/bin:/bin'},
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            if getattr(stack.hooks(), 'ORBIT_TP2', False):
                self.assertRegex(result.stdout, r'(?m)^Would run: .*orbit prepare .* --gpu 0 -- ')
                self.assertRegex(result.stdout, r'(?m)^.*orbit run .* --tensor-parallel 2 ')
            else:
                self.assertRegex(result.stdout, r'(?m)^Would run: .*ignition export .* --no-gpu-kv-codec(?: |$)')
