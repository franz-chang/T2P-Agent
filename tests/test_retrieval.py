import unittest
from types import SimpleNamespace

from t2p.policy import QwenPolicy, context_for, PromptBudgetExceeded
from t2p.protocol import ReplayMemory, UNKNOWN_STATE
from t2p.retrieval import Features, resolve_mode, support, trim_windows


def objective(history, items=("x", "y"), nav=True):
    cards = [dict(item_id=item, bbox_id=i, groups=["g"]) for i, item in enumerate(items)]
    actions = [dict(type="CLICK_ITEM", item_id=item, bbox_id=i) for i, item in enumerate(items)]
    if nav:
        actions.append(dict(type="NAVIGATE", destination="next_page"))
    return dict(history_items=history, sequence_prior=[], page_context=dict(
        legal_actions=actions, visible_items=cards, page_version="v", environment_origin="simulated"))


def case(user, history, action=0, items=("x", "y")):
    obj = objective(history, items)
    return dict(user=user, split="replay", case_id=f"{user}_{len(history)}",
                prefix_length=len(history), objective_state=obj, subjective_state=None,
                action=None if action is None else obj["page_context"]["legal_actions"][action],
                behavior_label={"target": "never show"})


def memory(rows, mode="dual-v1"):
    return ReplayMemory(rows, {r["user"] for r in rows}, mode=mode)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.query = objective(["p", "q"])
        self.rows = [case(str(i), ["p", str(i)]) for i in range(6)]
        self.rows += [case("nav", ["p"], -1), case("other", ["q"], -1)]

    def test_adapter_version(self):
        self.assertEqual(resolve_mode(), "dual-v1")
        self.assertEqual(resolve_mode(adapter={}), "legacy")
        self.assertEqual(resolve_mode(adapter={"memory_mode": "click-v1"}), "click-v1")
        with self.assertRaises(ValueError):
            resolve_mode("dual-v1", {})
        with self.assertRaises(ValueError):
            resolve_mode("bad")
        old = memory(self.rows, "legacy")
        self.assertNotIn("memory_mode", context_for(self.query, UNKNOWN_STATE, old, 5))

    def test_source_isolation(self):
        prev = case("ok", ["p"], None)
        hit = case("ok", ["p", "a"])
        rows = [case("owner", ["p"]), case("copy", ["p", "q"]), prev, hit,
                case("irrelevant", ["a"], 0, ["z"]), case("invalid", ["p"])]
        rows[-1]["action"] = dict(type="CLICK_ITEM", item_id="no", bbox_id=0)
        mem = memory(rows)
        def search(exclude=None):
            return mem.search(self.query, UNKNOWN_STATE, exclude=exclude, exclude_user="owner")
        self.assertEqual([r["case_id"] for r in search()], ["ok_2"])
        self.assertNotIn("never show", str(search()))
        self.assertEqual(len(search()[0]["trajectory_window"]), 2)
        self.assertEqual(len(search("ok_1")[0]["trajectory_window"]), 1)
        self.assertEqual(search("ok_2"), [])
        self.assertEqual(mem.search(self.query, UNKNOWN_STATE, k=0), [])
        with self.assertRaises(ValueError):
            memory([{**prev, "split": "test"}])

    def test_quota_and_legal_support(self):
        mem = memory(self.rows)
        retrieved = mem.search(self.query, UNKNOWN_STATE)
        self.assertEqual([r["memory_role"] for r in retrieved], ["click"] * 4 + ["navigation"])
        for limit in (3, 1, 0):
            self.assertEqual(trim_windows(retrieved, limit), mem.search(self.query, UNKNOWN_STATE, limit))
        no_nav = objective(["p", "q"], nav=False)
        clicks = mem.search(no_nav, UNKNOWN_STATE)
        self.assertEqual(len(clicks), 5)
        self.assertEqual(clicks, memory(self.rows, "click-v1").search(self.query, UNKNOWN_STATE))
        self.assertEqual(mem.search(self.query, UNKNOWN_STATE, k=1)[0]["memory_role"], "click")
        votes = support(retrieved, self.query)
        self.assertAlmostEqual(votes["exact_item_support"]["x"], sum(r["similarity"] for r in clicks[:4]))
        self.assertGreater(votes["navigation_support"], 0)
        self.assertFalse(support(clicks, objective(["p"], ["z"]))["exact_item_support"])
        nav_only = memory(self.rows[-2:]).search(self.query, UNKNOWN_STATE)
        self.assertEqual(len(nav_only), 1)
        self.assertFalse(support(nav_only, self.query)["group_support"])

    def test_scene_ranking_and_intent(self):
        q = objective(["a", "b", "c", "d", "e"])
        rows = [case("anchors", ["a", "e"], 0, ["z"]), case("scene", ["b", "c", "d"])]
        self.assertEqual(memory(rows).search(q, UNKNOWN_STATE)[0]["case_id"], "scene_3")
        def features(intent):
            return Features.build(q, {"preference_profile": [], "latent_intent": {
                "type": intent, "target_groups": []}})
        a = features("CONTINUE")
        self.assertAlmostEqual(a.score(features("UNKNOWN")), 1.)
        self.assertAlmostEqual(a.score(features("EXPLORE")), .93)

    def test_prompt_budget_freezes_consumed_windows(self):
        policy = QwenPolicy.__new__(QwenPolicy)
        policy.tokenizer = SimpleNamespace(encode=lambda code, **kw: [ord(code)])
        policy.code_mode = "fixed"
        for budget in (3, 1, 0):
            context = context_for(self.query, UNKNOWN_STATE, memory(self.rows), 5)
            def encode(*args, extra_payload):
                payload = extra_payload({})
                if len(payload["retrieved"]) > budget:
                    raise PromptBudgetExceeded("too long")
                return payload
            policy._encode_objective = encode
            payload, _ = policy._action_inputs(context)
            self.assertEqual(len(context["retrieved"]), budget)
            self.assertEqual(payload["retrieved"], context["retrieved"])
            self.assertEqual(payload["support"], support(context["retrieved"], self.query))
            self.assertEqual(payload["support"]["navigation_support"] > 0, budget == 3)
