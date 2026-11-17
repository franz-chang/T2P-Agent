import unittest

from t2p.browser import (M1Policy, RandomPolicy, SimulatedBrowserEnv, _episode_manifest,
                         _gini, _js_divergence, evaluate_policy, summarize_episodes)


class StaticPrior:
    def topk(self, history, k):
        return [{"item_id": item, "score": 1.0 / (i + 1)} for i, item in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"])][:k]


class TargetPolicy:
    last_generation_text = ""
    last_generation_error = None
    last_generation_hit_limit = False
    def act(self, objective, max_new_tokens=512):
        action = objective["page_context"]["legal_actions"][0]
        return {"subjective_state": {"preference_profile": [], "latent_intent": {"type": "UNKNOWN", "confidence": "LOW", "target_groups": []}, "evidence_ids": []}, "action": action, "retrieval_evidence_ids": []}


class BrowserEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.items = {str(i): {"title": str(i), "groups": ["Drama"]} for i in range(1, 22)}
        self.sequences = {"u1": ["1", "2", "3"], "u2": ["1", "4", "5"], "u3": ["1", "99"]}
        self.prior = StaticPrior()

    def test_distribution_metrics_are_well_defined(self):
        support = ["a", "b", "c"]
        uniform = {"a": 1, "b": 1, "c": 1}
        concentrated = {"a": 3}
        self.assertAlmostEqual(_js_divergence(uniform, uniform, support), 0.0, places=12)
        self.assertAlmostEqual(_js_divergence(uniform, concentrated, support),
                               _js_divergence(concentrated, uniform, support), places=12)
        self.assertGreater(_js_divergence(uniform, concentrated, support), 0.0)
        self.assertAlmostEqual(_gini(uniform, support), 0.0, places=12)
        self.assertAlmostEqual(_gini(concentrated, support), 2 / 3, places=12)

    def test_behavioral_metrics_disclose_missing_human_trajectory(self):
        episodes = evaluate_policy(TargetPolicy(), self.sequences, self.prior, self.items, 1,
                                   episode_manifest=[{"user": "u1", "prefix_length": 1}])
        behavior = summarize_episodes(episodes)["behavioral_similarity"]
        self.assertFalse(behavior["human_trajectory_match_available"])
        self.assertIn("human_proxy_item_jsd", behavior)
        self.assertIn("model_selected_item_gini_user_bootstrap_95", behavior)
        self.assertEqual(behavior["human_proxy_item_jsd_user_bootstrap_95"]["unit"], "user")

    def test_manifest_is_seeded_and_valid(self):
        a = _episode_manifest(self.sequences, 2, 7)
        self.assertEqual(a, _episode_manifest(self.sequences, 2, 7))
        self.assertTrue(all(row["user"] in self.sequences for row in a))

    def test_target_not_inserted_into_page_and_visibility_reported(self):
        env = SimulatedBrowserEnv(["1"], "21", self.prior, self.items)
        page = env.objective()["page_context"]["visible_items"]
        self.assertNotIn("21", [x["item_id"] for x in page])
        episodes = evaluate_policy(TargetPolicy(), self.sequences, self.prior, self.items, 1, episode_manifest=[{"user": "u3", "prefix_length": 1}])
        self.assertFalse(episodes[0]["target_in_candidate_prior"])
        self.assertFalse(episodes[0]["target_visible_initial"])

    def test_m1_and_random_return_valid_schema_actions(self):
        objective = SimulatedBrowserEnv(["1"], "2", self.prior, self.items).objective()
        for policy in (M1Policy(), RandomPolicy(1)):
            result = policy.act(objective)
            self.assertIn(result["action"], objective["page_context"]["legal_actions"])

    def test_metrics_have_denominators_and_intervals(self):
        episodes = evaluate_policy(TargetPolicy(), self.sequences, self.prior, self.items, 2,
                                   episode_manifest=[{"user": "u1", "prefix_length": 1}, {"user": "u2", "prefix_length": 1}])
        summary = summarize_episodes(episodes)
        self.assertEqual(summary["episodes"], 2)
        self.assertIn("lower", summary["task_success_rate_wilson_95"])
        self.assertIn("target_visible_initial_rate", summary)
        self.assertTrue(all("page_version" in row for ep in episodes for row in ep["trajectory"]))


if __name__ == "__main__":
    unittest.main()
