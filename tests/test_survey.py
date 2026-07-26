import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from constants import OUTPUT_COLUMNS
from text_utils import parse_response, validate_response, word_count
from utils import create_dataset


class SurveyTests(unittest.TestCase):
    def test_dataset_contract(self):
        data = create_dataset(ROOT / "data/question_set_main.csv", 10)
        self.assertEqual(len(data), 300)
        self.assertEqual(list(data[0]), OUTPUT_COLUMNS)
        self.assertEqual(min(row["llm_round"] for row in data), 1)
        self.assertEqual(max(row["llm_round"] for row in data), 10)

    def test_json_response(self):
        answer, confidence = parse_response(
            '```json\n{"Answer": "1.09 C", "Confidence": "Very High"}\n```'
        )
        self.assertEqual((answer, confidence), ("1.09 C", "Very High"))
        self.assertEqual(
            validate_response(answer, confidence),
            (True, "1.09 C", "Very High"),
        )

    def test_loose_response_and_lengths(self):
        answer, confidence = parse_response(
            "{Answer: approximately 30%, Confidence: high}"
        )
        self.assertEqual((answer, confidence), ("approximately 30%", "high"))
        self.assertEqual(word_count(answer), 2)


if __name__ == "__main__":
    unittest.main()
