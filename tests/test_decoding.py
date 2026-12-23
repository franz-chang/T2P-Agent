import random
import unittest
from collections import Counter
from types import SimpleNamespace

from scripts.run import browse_episode, navigation_metrics, trace
from t2p.decoding import browsing_metrics, choose_action
from t2p.protocol import Feed, ReplayMemory, UNKNOWN_STATE


class Prior:
    def topk(self, history, k, **kwargs):
        return [{"item_id": str(i), "score": 1 / 24} for i in range(24)]


def make_feed(history=("0",)):
    cards = {str(i): {"title": str(i), "groups": ["Drama"]} for i in range(24)}
    return Feed(list(history), Prior(), cards, page_size=8, max_steps=3)


class Student:
    def state(self, objective):
        return UNKNOWN_STATE

    def distributions(self, context):
        n = len(context["objective"]["page_context"]["legal_actions"])
        return ([0.07] * 8 + [0.44] if n == 9 else [0.125] * 8), [0.125] * 8


class DecoderTest(unittest.TestCase):
    def setUp(self):
        self.page = make_feed().objective(0)
        self.probs = [0.07] * 8 + [0.44]
        self.mem = ReplayMemory([], {})

    def test_single_navigation_does_not_compete_with_card_type(self):
        action, masses = choose_action(self.page, self.probs, "flat")
        self.assertEqual(action["type"], "NAVIGATE")
        self.assertAlmostEqual(masses["CLICK_ITEM"], 0.56)
        best, _ = choose_action(self.page, self.probs, "type_greedy")
        self.assertEqual(best["type"], "CLICK_ITEM")
        nav, _ = choose_action(self.page, [0.05] * 8 + [0.60], "type_greedy")
        self.assertEqual(nav["type"], "NAVIGATE")

    def test_sampling_preserves_joint_and_is_order_independent(self):
        def draw(seed):
            return choose_action(self.page, self.probs, "sample", seed)[0].get("item_id", "next")
        sample = [draw(i) for i in range(2000)]
        self.assertEqual(sample[::-1], [draw(i) for i in reversed(range(2000))])
        counts = Counter(sample)
        self.assertAlmostEqual(counts["next"] / 2000, 0.44, delta=0.04)
        for i in range(8):
            self.assertAlmostEqual(counts[str(i)] / 2000, 0.07, delta=0.025)

    def test_only_legal_actions_with_nonzero_probability(self):
        last = make_feed().objective(2)
        for mode in ("sample", "flat", "type_greedy"):
            action, mass = choose_action(last, [0] * 7 + [1], mode)
            self.assertEqual(action["item_id"], "23")
            self.assertEqual(mass, {"CLICK_ITEM": 1.0})
            self.assertEqual(choose_action(self.page, [0] * 8 + [1], mode)[0]["type"], "NAVIGATE")
        for bad in ([], [1], [0] * 9, [1] * 8 + [-1], [1] * 8 + [float("nan")]):
            with self.assertRaises(ValueError):
                choose_action(self.page, bad)

    def test_decisions_do_not_use_held_out_target(self):
        args = SimpleNamespace(rag_k=0, seed=42, decoding="sample")
        def simulate(target):
            return browse_episode(args, Student(), {"u": ["0", target]}, "u", 1, make_feed, self.mem)
        first, last = simulate("0"), simulate("23")
        self.assertEqual(first["trajectory"], last["trajectory"])
        for event in first["trajectory"]:
            self.assertEqual(event["action"], choose_action(event["context"]["objective"],
                                                           event["action_probabilities"])[0])
        self.assertEqual(navigation_metrics([first, last])["navigation_required_episodes"], 1)
        self.assertEqual(browsing_metrics([first, last])["executed_legal_rate"], 1.0)

    def test_trace_and_opd_random_stream(self):
        def run(**kw):
            return trace(make_feed(), self.mem, 0, random.Random(42), Student(), **kw)
        self.assertEqual(len(run(decoding="flat")), 3)
        self.assertEqual(len(run(decoding="type_greedy")), 1)
        self.assertEqual({len(run(decoding="sample", seed=i)) for i in range(100)}, {1, 2, 3})
        expected_rng = random.Random(42)
        for event in run():
            actions = event["context"]["objective"]["page_context"]["legal_actions"]
            probs = self.probs if len(actions) == 9 else [0.125] * 8
            self.assertEqual(event["action"], actions[expected_rng.choices(range(len(actions)), weights=probs)[0]])
            self.assertNotIn("decoding", event)


class ActionBindingsTest(unittest.TestCase):
    def test_prompt_and_target_ids_round_trip(self):
        from t2p.policy import QwenPolicy
        fake = QwenPolicy.__new__(QwenPolicy)
        fake.tokenizer = SimpleNamespace(encode=lambda code, **kw: [ord(code)])
        fake._encode_objective = lambda *a, extra_payload: extra_payload({})
        seen = set()
        for mode in ("fixed", "per_page_v1"):
            fake.code_mode = mode
            for n in range(32):
                obj = make_feed([str(n % 24)]).objective()
                context = {"objective": obj, "state": UNKNOWN_STATE, "retrieved": []}
                payload, ids = fake._action_inputs(context)
                book = payload["legal_action_codes"]
                self.assertEqual(list(book), list("ABCDEFGHI"))
                self.assertEqual([book[chr(i)] for i in ids], obj["page_context"]["legal_actions"])
                self.assertEqual((payload, ids), fake._action_inputs(context))
                if mode == "fixed":
                    self.assertEqual(ids, list(map(ord, "ABCDEFGHI")))
                else:
                    seen.add(ids[-1])
        self.assertGreater(len(seen), 1)

    def test_adapter_compatibility(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from t2p.policy import QwenPolicy, action_code_mode
        self.assertEqual(action_code_mode(None, True), "per_page_v1")
        with TemporaryDirectory() as d:
            self.assertEqual(action_code_mode(d, True), "fixed")
            self.assertEqual(action_code_mode(d, False), "fixed")
            q = QwenPolicy.__new__(QwenPolicy)
            q.processor = q.model = SimpleNamespace(save_pretrained=lambda p: None)
            q.code_mode = "per_page_v1"
            q.save(Path(d) / "adapter")
            self.assertEqual(action_code_mode(Path(d) / "adapter", False), "per_page_v1")
            self.assertEqual(action_code_mode(Path(d) / "adapter", True), "per_page_v1")
