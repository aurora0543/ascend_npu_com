"""Regression checks for paired communication metrics with missing windows."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from plot import plot, print_metrics


class PlotMetricsTests(unittest.TestCase):
    def test_missing_time_and_payload_do_not_enter_paired_arithmetic(self):
        rows = [('layers-0', 0, 'decode token', 56, None, 401408),
                ('layers-16', 0, 'decode token', 40, None, 286720),
                ('layers-0', 0, 'decode profile (16 steps)', 112, 10, 819200),
                ('layers-16', 0, 'decode profile (16 steps)', 80, 7, 589824)]
        samples = [(*row, 0) for row in rows]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_metrics(rows, 'experiment5', 'test data', samples)
        self.assertIn('calls -28.6%', output.getvalue())
        self.assertIn('accumulated event time -30.0%', output.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'metrics.png'
            plot(rows, 'experiment5', 'test data', image, samples)
            self.assertGreater(image.stat().st_size, 1000)

    def test_pair_ids_preserve_reverse_order(self):
        rows = [('baseline', 1, 'service window', 100, 15, None),
                ('prefix_cache', 1, 'service window', 100, 15, None)]
        # Independent medians are equal, but paired changes are +100%, -50%.
        samples = [('baseline', 1, 'service window', 100, 10, None, 0),
                   ('prefix_cache', 1, 'service window', 100, 20, None, 0),
                   ('prefix_cache', 1, 'service window', 100, 10, None, 1),
                   ('baseline', 1, 'service window', 100, 20, None, 1)]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_metrics(rows, 'experiment1', 'test data', samples)
        self.assertIn('accumulated event time +25.0% (n=2 pairs)', output.getvalue())


if __name__ == '__main__':
    unittest.main()
