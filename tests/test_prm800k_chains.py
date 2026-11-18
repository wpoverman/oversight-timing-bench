import json
import unittest

from oversight_bench.education.prm800k_chains import DATA, chain, load_problems

INFO = {"problem_id": "test/algebra/1.json", "subject": "Algebra", "level": 2, "split": "test"}


def completion(text, rating):
    return {"text": text, "rating": rating, "flagged": False}


RECORD = {
    "timestamp": "2022-08-01T00:00:00",
    "question": {"problem": "Solve x + 1 = 3.", "ground_truth_answer": "2"},
    "label": {
        "finish_reason": "solution",
        "steps": [
            {
                "completions": [
                    completion("x = 4", -1),
                    completion("x = 2", 1),
                    completion("x = 4", -1),
                ],
                "human_completion": None,
                "chosen_completion": 1,
            },
            {
                "completions": [completion("Done.", 0)],
                "human_completion": {"text": "Subtract 3.", "rating": None, "corrected_rating": -1},
                "chosen_completion": None,
            },
            {
                "completions": None,
                "human_completion": {"text": "# Answer\n\n2", "rating": None},
                "chosen_completion": None,
            },
        ],
    },
}


class ChainTest(unittest.TestCase):
    def test_chain_keeps_path_pitfalls_and_drops_rejected_steps(self):
        entry = chain(RECORD, INFO)
        self.assertEqual([s["text"] for s in entry["steps"]], ["x = 2", "# Answer\n\n2"])
        self.assertEqual(entry["steps"][0]["wrong"], ["x = 4"])
        self.assertEqual(entry["dropped_steps"], 1)
        self.assertEqual(entry["steps"][0]["skill"], "Algebra")
        self.assertIsNone(entry["steps"][0]["load_bearing"])

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "chains not built")
    def test_built_split_is_by_problem(self):
        ids = {}
        for split in ("train", "test"):
            data = json.loads((DATA / f"prm800k_chains_{split}.json").read_text(encoding="utf-8"))
            ids[split] = {entry["id"] for entry in data["problems"]}
            self.assertEqual(len(load_problems(split)), len(ids[split]))
        self.assertEqual((len(ids["train"]), len(ids["test"])), (808, 90))
        self.assertFalse(ids["train"] & ids["test"])


if __name__ == "__main__":
    unittest.main()
