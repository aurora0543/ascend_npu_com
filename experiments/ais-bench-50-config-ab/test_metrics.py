"""Check SLO boundaries and denominator independently of server performance."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from summarize import summarize


class AttainmentTests(unittest.TestCase):
    def data(self):
        return dict(id=list(range(50)), prefill_latency=[2000.0]*50,
                    seq_latency=[14700.0]*50, generate_tokens_len=[128]*50,
                    is_success=[True]*50, is_empty=[False]*50)

    def run_data(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ais_bench").mkdir()
            (root / "ais_bench/requests_details.json").write_text(json.dumps({"requests": data}))
            with contextlib.redirect_stdout(io.StringIO()):
                return summarize(root)

    def test_thresholds_are_inclusive(self):
        summary = self.run_data(self.data())
        self.assertEqual(summary["both_pass_rate"], 1.0)
        self.assertEqual(summary["tpot_ms"]["p95"], 100.0)

    def test_failed_short_and_slow_requests_stay_in_denominator(self):
        data = self.data()
        data["is_success"][0] = False
        data["generate_tokens_len"][1] = 1
        data["prefill_latency"][2] = 2001.0
        data["seq_latency"][2] = 14701.0
        data["seq_latency"][3] = 14701.0
        summary = self.run_data(data)
        self.assertEqual(summary["requests"], 50)
        self.assertEqual(summary["both_pass_rate"], 46/50)

    def test_all_failed_has_no_invented_latency(self):
        data = self.data()
        data["is_success"] = [False]*50
        summary = self.run_data(data)
        self.assertEqual(summary["both_pass_rate"], 0.0)
        self.assertIsNone(summary["ttft_ms"])
        self.assertIsNone(summary["tpot_ms"])


if __name__ == "__main__":
    unittest.main()
