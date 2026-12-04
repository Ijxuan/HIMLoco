from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from rsl_rl.utils.tensorboard_writer import RollingScalarWriter


class TestRollingScalarWriter(unittest.TestCase):
    def test_live_read_across_rollovers_with_existing_log(self):
        with tempfile.TemporaryDirectory() as log_dir:
            # Mimic a directory that already contains an event file.
            with SummaryWriter(log_dir) as legacy:
                legacy.add_scalar("Train/mean_reward", -1.0, 0, walltime=1000.0)

            limit = 180
            reader = EventAccumulator(log_dir, size_guidance={"scalars": 0})
            expected = [(0, -1.0, 1000.0)]
            with closing(RollingScalarWriter(log_dir, max_file_bytes=limit)) as writer:
                for step in range(1, 61):
                    value, walltime = step / 2, 1000.0 + step
                    writer.add_scalar("Train/mean_reward", value, step, walltime=walltime)
                    writer.flush()
                    expected.append((step, value, walltime))
                    points = reader.Reload().Scalars("Train/mean_reward")
                    self.assertEqual([(p.step, p.value, p.wall_time) for p in points], expected)

            parts = sorted(Path(log_dir).glob("events.out.tfevents.*.~*"))
            self.assertGreater(len(parts), 10)
            self.assertTrue(all(part.stat().st_size <= limit for part in parts))
            reloaded = EventAccumulator(log_dir, size_guidance={"scalars": 0}).Reload()
            self.assertEqual(reloaded.Scalars("Train/mean_reward"), points)
