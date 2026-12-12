import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from t2p.data import prepare
from t2p.protocol import (
    CalibrationConfig, Feed, ReplayMemory, Tendency, UNKNOWN_STATE, calibrate,
    joint_target, make_replay_case, make_targets, merge_states, parse_tendency, prepare_splits,
    read_json, trajectory_id, write_json,
)
from scripts.run import (calibration_rows, comparison_panel, examples, match_panel, navigation_metrics,
                         rollout_diagnostics, state_diagnostics, trace)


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

    def test_dated_catalog_filters_candidates_at_prefix_cutoff(self):
        feed = Feed(["A"], Prior(), ITEMS, page_size=2, max_steps=2, as_of=12,
                    availability={"A": 10, "B": 13})
        self.assertEqual([row["item_id"] for row in feed.candidates], ["A", "C"])
        self.assertIsNone(feed.supervised_action("B"))
        with self.assertRaises(ValueError):
            Feed(["A"], Prior(), ITEMS, availability={"A": 10})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "movies.dat").write_text("1::A::drama\n2::B::comedy\n")
            (root / "ratings.dat").write_text("1::2::5::20\n1::1::5::10\n1::1::5::20\n")
            evidence = root / "availability.json"
            write_json(evidence, {"2": 19})
            source = root / "source"
            prepare(root, source, metadata_availability=evidence)
            output = root / "prepared"
            manifest = prepare_splits(source, output)
            partition = next(name for name, count in manifest["counts"].items() if count)
            self.assertEqual(read_json(output / f"{partition}_timestamps.json"), {"1": [10, 20, 20]})
            self.assertEqual(read_json(output / f"{partition}_sequences.json"), {"1": ["1", "2", "1"]})
            self.assertEqual(manifest["catalog_items_with_verified_availability"], 1)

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

    def test_rag_excludes_entire_training_user_and_returns_prior_window(self):
        first = make_replay_case(self.feed, "u", 3, lambda: "A")
        first["subjective_state"] = UNKNOWN_STATE
        second = make_replay_case(self.feed, "u", 4, lambda: "B")
        second["subjective_state"] = UNKNOWN_STATE
        other = make_replay_case(self.feed, "v", 3, lambda: "A")
        other["subjective_state"] = UNKNOWN_STATE
        memory = ReplayMemory([first, second, other], {"u": [], "v": []})
        query = Feed(["A", "A", "A"], Prior(), ITEMS, page_size=2, max_steps=2).objective()
        retrieved = memory.search(query, UNKNOWN_STATE, exclude_user="u")
        self.assertEqual([row["trajectory_id"] for row in retrieved], [trajectory_id("v")])
        self.assertTrue(all(step["position"] <= row["position"]
                            for row in retrieved for step in row["trajectory_window"]))
        self.assertTrue(all("behavior_label" not in step
                            for row in retrieved for step in row["trajectory_window"]))

    def test_objective_only_position_is_retrievable(self):
        row = make_replay_case(self.feed, "u", 3, lambda: "D")
        memory = ReplayMemory([row], {"u"})
        query = Feed(["A", "A", "A"], Prior(), ITEMS, page_size=2, max_steps=2).objective()
        retrieved = memory.search(query, UNKNOWN_STATE)
        self.assertEqual(len(retrieved), 1)
        self.assertIsNone(retrieved[0]["action"])
        self.assertIsNone(retrieved[0]["subjective_state"])
        self.assertNotIn("user", retrieved[0])

    def test_state_samples_merge_only_when_all_semantic_fields_match(self):
        first = {"preference_profile": [["drama", "LOW"]],
                 "latent_intent": {"type": "CONTINUE", "target_groups": ["drama"], "confidence": "LOW"},
                 "evidence_ids": ["history_item_0"]}
        second = {**first, "latent_intent": {**first["latent_intent"], "confidence": "HIGH"},
                  "evidence_ids": ["page_card_0"]}
        states = [first, second, {**first, "evidence_ids": ["page_card_0"]},
                  {**first, "preference_profile": [["drama", "HIGH"]]},
                  {**first, "latent_intent": {**first["latent_intent"], "target_groups": ["comedy"]}}]
        merged = merge_states(states, self.objective)
        self.assertEqual(merged, merge_states(reversed(states), self.objective))
        self.assertEqual(len(merged), 4)
        repeated = next(entry for entry in merged if entry["weight"] == 0.4)
        self.assertEqual(repeated["state"]["evidence_ids"], ["history_item_0", "page_card_0"])
        self.assertEqual(state_diagnostics(merge_states([{}], self.objective))["effective_states"], 0)

    def test_visibility_reports_logged_item_without_requiring_rule(self):
        diagnostics = {}
        sequences = {"u": ["A", "D", "A", "C"], "v": ["A", "D", "A", "D"]}
        refs = [("u", 3), ("v", 3)]
        rows = calibration_rows(sequences, refs, lambda _: self.feed, None, None, 0, [],
                                diagnostics=diagnostics)
        self.assertEqual(rows, [])
        self.assertEqual(diagnostics["next_item_visible_prefix_rate"], 0.5)
        self.assertEqual(diagnostics["next_item_visible_page_rate"], 0.25)
        episodes = [{"target_item": "C", "navigation_required": True, "trajectory": [
            {"action": {"type": "NAVIGATE"}, "context": {"objective": self.objective}},
            {"action": {"type": "CLICK_ITEM"}, "context": {"objective": self.feed.objective(1)}},
        ]}]
        report = navigation_metrics(episodes)
        self.assertEqual(report["navigation_start_rate"], 1.0)
        self.assertEqual(report["navigation_reach_rate"], 1.0)

    def test_rule_support_across_states_and_locked_comparison_pages(self):
        items = {**ITEMS, "B": {**ITEMS["B"], "groups": ["drama"]}}
        objective = Feed(["A", "D", "A"], Prior(), items, page_size=2, max_steps=2).objective()
        rule = Tendency("CONTINUE", 3, 2)
        continuing = {**UNKNOWN_STATE, "latent_intent": {**UNKNOWN_STATE["latent_intent"], "type": "CONTINUE"}}
        candidates = [{"state": continuing, "weight": 0.5, "click_probabilities": [0.9, 0.1]},
                      {"state": UNKNOWN_STATE, "weight": 0.5, "click_probabilities": [0.1, 0.9]}]
        self.assertEqual(rule.mask(objective, continuing), [1, 1])
        self.assertTrue(rule.supported(objective, candidates))
        self.assertFalse(rule.supported(objective, candidates[:1]))
        self.assertAlmostEqual(state_diagnostics(candidates)["mean_pairwise_click_tv"], 0.8)
        event = {"step": 1, "context": {"objective": objective}, "state_candidates": candidates}
        trajectories = [[event]]
        reports = {rule: {"alpha": 0.5, "check_delta": 0.1}}
        targets = list(make_targets(trajectories, reports))
        panel = comparison_panel(targets, targets, 2)
        self.assertEqual(match_panel(targets, panel), targets)
        self.assertEqual(match_panel([], panel), [])
        self.assertEqual(rollout_diagnostics(trajectories, reports, targets)[1]["update_page_rate"], 0)
        self.assertEqual(rollout_diagnostics(trajectories, reports, targets, trained=True)[1]["update_page_rate"], 1)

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

    def test_joint_state_item_calibration(self):
        rule = Tendency("CONTINUE", 3, 2)
        continue_state = {**UNKNOWN_STATE, "latent_intent": {"type": "CONTINUE", "target_groups": [], "confidence": "LOW"}}
        explore_state = {**UNKNOWN_STATE, "latent_intent": {"type": "EXPLORE", "target_groups": [], "confidence": "LOW"}}
        candidates = [{"state": continue_state, "weight": 0.5, "click_probabilities": [0.5, 0.5]},
                      {"state": explore_state, "weight": 0.5, "click_probabilities": [0.5, 0.5]}]
        weights, conditional, marginal = joint_target(candidates, rule, self.objective, 0.5)
        self.assertGreater(weights[0], 0.5)
        self.assertGreater(conditional[0][0], 0.5)
        self.assertEqual(conditional[1], [0.5, 0.5])
        self.assertGreater(marginal[0], 0.5)
        report = calibrate([rule], [("fit", self.objective, "A", candidates)],
                           [("check", self.objective, "A", candidates)],
                           CalibrationConfig(min_samples=1, min_users=1))
        self.assertEqual(report[rule]["alpha"], 0.5)
        only_explore = [candidates[1] | {"weight": 1.0}]
        self.assertEqual(calibrate([rule], [("fit", self.objective, "A", only_explore)],
                                   [("check", self.objective, "A", only_explore)],
                                   CalibrationConfig(min_samples=1, min_users=1))[rule]["fit_samples"], 0)
