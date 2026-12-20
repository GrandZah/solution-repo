"""Проверка правил выбора цены без весов и исходных переписок."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from answer import answer, combine_scores  # noqa: E402
from candidates import buyer_sums  # noqa: E402


class DecisionTests(unittest.TestCase):
    def test_buyer_only_and_exact_spelling(self):
        payload = json.dumps(
            [
                {"side": True, "text": "За 15 тысяч отдам."},
                {"side": False, "text": "За 12,5к заберу. Или 12 000 ₽ сегодня."},
                {"side": False, "text": "12,5к?"},
            ]
        )
        self.assertEqual(buyer_sums(payload), ["12,5к", "12 000 ₽"])

    def test_different_candidate_lists(self):
        scores = combine_scores({"10к": 0.5, "15к": 0.25}, {"15к": 0.5, "20к": 0.25})
        self.assertEqual(scores, {"10к": 0.5, "15к": 0.375, "20к": 0.125})

    def test_threshold_includes_equality(self):
        row = {"vertical": "Services", "chat_id": "007"}
        self.assertEqual(answer(row, {"007": {"5 тыс": 0.42}}, {}), "5 тыс")
        self.assertEqual(answer(row, {"007": {"5 тыс": 0.41}}, {}), "NONE")

    def test_no_price_candidates(self):
        row = {"vertical": "Goods", "chat_id": "001"}
        self.assertEqual(answer(row, {"001": {"NONE": 1.0}}, {}), "NONE")
