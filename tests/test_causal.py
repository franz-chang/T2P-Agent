import unittest

from t2p.replay import make_case


class SpyPrior:
    def topk(self, history, k):
        assert history == ["1"]
        return [{"item_id": "2", "score": 0.8}]


class SpyTeacher:
    def infer_state(self, objective):
        assert "3" not in str(objective)
        return None


class CausalReplayTest(unittest.TestCase):
    def test_target_not_in_page_or_teacher(self):
        items = {x: {"title": x, "groups": ["Drama"]} for x in ["1", "2", "3"]}
        case = make_case(["1"], "3", SpyPrior(), items, SpyTeacher())
        self.assertEqual(case["behavior_label"]["execution_mode"], "NAVIGATE")
        self.assertEqual(case["action"]["type"], "NAVIGATE")
        self.assertEqual(case["teacher_status"], "pending_api")


if __name__ == "__main__":
    unittest.main()
