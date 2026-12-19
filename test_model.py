import unittest

from generate_data import generate_rows
from model import evaluate, load_rows


class CreditRiskTests(unittest.TestCase):
    def test_synthetic_data_is_reproducible_and_binary(self):
        first = generate_rows(100)
        self.assertEqual(first, generate_rows(100))
        self.assertEqual({row["defaulted"] for row in first}, {0, 1})

    def test_model_metrics_are_bounded(self):
        x, y = load_rows()
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x[0]), 5)
        result = evaluate()
        for name in ("accuracy", "precision", "recall", "positive_rate"):
            self.assertGreaterEqual(result[name], 0.0)
            self.assertLessEqual(result[name], 1.0)
        self.assertGreater(result["test_rows"], 0)


if __name__ == "__main__":
    unittest.main()
