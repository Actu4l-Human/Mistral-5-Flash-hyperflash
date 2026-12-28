from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import orbit_memory


class ReclaimTests(unittest.TestCase):
    def test_pressure_only_and_post_reclaim_measurement(self):
        with patch.object(orbit_memory, 'available', side_effect=[104, 90, 105]), \
             patch.object(orbit_memory, 'idle', return_value=True), \
             patch.object(orbit_memory, 'drop_caches') as drop:
            orbit_memory.ensure(104)
            drop.assert_not_called()
            orbit_memory.ensure(104)
            drop.assert_called_once_with()

    def test_never_flush_busy_gpu(self):
        with patch.object(orbit_memory, 'available', return_value=91), \
             patch.object(orbit_memory, 'idle', return_value=False), \
             patch.object(orbit_memory, 'drop_caches') as drop:
            with self.assertRaises(RuntimeError):
                orbit_memory.ensure(104)
            drop.assert_not_called()

    def test_refuse_insufficient_capacity_after_one_attempt(self):
        with patch.object(orbit_memory, 'available', side_effect=[91, 103]), \
             patch.object(orbit_memory, 'idle', return_value=True), \
             patch.object(orbit_memory, 'drop_caches') as drop:
            with self.assertRaises(RuntimeError):
                orbit_memory.ensure(104)
            drop.assert_called_once_with()

    def test_unexpected_peer_does_not_run_privileged_command(self):
        for name in ('-oProxyCommand=bad', 'spark; false', 'other.spark'):
            with self.subTest(name=name), patch.object(orbit_memory.subprocess, 'run') as run:
                with self.assertRaises(ValueError):
                    orbit_memory.check_pair(name, 'other', 104)
                run.assert_not_called()
