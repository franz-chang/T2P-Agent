import unittest

from t2p.v2 import (
    CalibrationConfig, Feed, ReplayMemory, Tendency, UNKNOWN_STATE, calibrate,
    make_replay_case, make_targets, parse_tendency,
)
from scripts.run_v2 import examples, trace


class Prior:
    def topk(self, history, k, *, include_seen):
        assert include_seen
        return [{"item_id": item, "score": 0.25} for item in ("A", "B", "C")]


ITEMS = {item: {"title": item, "groups": [group]}
         for item, group in zip(("A", "B", "C", "D"), ("drama", "comedy", "drama", "drama"))}


class ProposalProtocol(unittest.TestCase):
    def setUp(self):
        self.feed = Feed(["A", "D", "A"], Prior(), ITEMS, page_size=2, max_steps=2)
        self.objective = self.feed.objective()

    def test_frozen_target_and_budget(self):
        self.assertEqual(self.feed.supervised_action("A")["type"], "CLICK_ITEM")
        self.assertEqual(self.feed.supervised_action("C")["type"], "NAVIGATE")
        self.assertIsNone(self.feed.supervised_action("D"))
        observed = []

        class Teacher:
            def infer_state(self, objective):
                observed.append(objective)
                return UNKNOWN_STATE

        def target():
            self.assertEqual(observed, [self.objective])
            return "D"

        row = make_replay_case(self.feed, "u", 3, target, Teacher())
        self.assertIsNone(row["action"])
        memory = ReplayMemory([row], {"u"})
        self.assertEqual([e["mode"] for e in examples([row], [], memory, 5)], ["state"])

    def test_rag_excludes_current_case_and_heldout(self):
        row = make_replay_case(self.feed, "u", 3, lambda: "A")
        row["subjective_state"] = UNKNOWN_STATE
        memory = ReplayMemory([row], {"u"})
        query = Feed(["A", "A", "A"], Prior(), ITEMS, page_size=2, max_steps=2).objective()
        out = memory.search(query, UNKNOWN_STATE)[0]
        self.assertEqual(out["action"]["item_id"], "A")
        self.assertNotIn("behavior_label", out)
        self.assertEqual(memory.search(self.objective, UNKNOWN_STATE), [])
        self.assertEqual(memory.search(query, UNKNOWN_STATE, exclude=row["case_id"]), [])
        with self.assertRaises(ValueError):
            ReplayMemory([row], {"heldout"})

    def test_calibrate_then_distill(self):
        config = CalibrationConfig(min_samples=1, min_users=1)
        rule = Tendency("CONTINUE", 3, 2)
        baseline = [0.5, 0.5]
        fit = [("fit", self.objective, "A", baseline)]
        check = [("check", self.objective, "A", baseline)]
        accepted = calibrate([rule], fit, check, config)
        self.assertEqual(accepted[rule]["alpha"], 0.5)
        rejected = calibrate([rule], fit, [("check", self.objective, "B", baseline)], config)
        self.assertEqual(rejected[rule]["alpha"], 0.0)
        with self.assertRaises(ValueError):
            calibrate([rule], fit, fit, config)
        import random
        trajectory = trace(self.feed, ReplayMemory([], {}), 0, random.Random(42), greedy=True)
        proposal = {"direction": "CONTINUE", "window": 3, "min_count": 2, "evidence_steps": [1]}
        self.assertEqual(parse_tendency(proposal, trajectory), rule)
        target = list(make_targets([trajectory], accepted))[0]
        self.assertGreater(target["target_distribution"][0], 0.5)
        self.assertAlmostEqual(sum(target["target_distribution"]), 1.0)
        self.assertNotIn("next_item", target)
        self.assertEqual(list(make_targets([trajectory], rejected)), [])
