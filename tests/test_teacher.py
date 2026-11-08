import io
import json
import os
import unittest
from unittest.mock import patch

from t2p.teacher import ZhipuTeacher


class TeacherAdapterTest(unittest.TestCase):
    def test_placeholder_key_is_rejected(self):
        with patch.dict(os.environ, {"ZAI_API_KEY": "PLACEHOLDER"}):
            with self.assertRaises(RuntimeError):
                ZhipuTeacher()

    def test_chat_request_uses_prefix(self):
        captured = {}
        state = {"preference_profile": [["Drama", "HIGH"]],
                 "latent_intent": {"type": "CONTINUE", "target_groups": ["Drama"], "confidence": "MEDIUM"},
                 "evidence_ids": ["history_item_0"]}
        def transport(request, **options):
            captured["url"] = request.full_url
            captured["auth"] = request.get_header("Authorization")
            captured["payload"] = json.loads(request.data)
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(state)}}]}).encode())
        teacher = ZhipuTeacher(api_key="test-key", transport=transport)
        objective = {"history_items": ["1"], "history_context": [{"item_id": "1", "groups": ["Drama"]}],
                     "page_context": {"visible_items": [], "page_version": "abc"}, "sequence_prior": []}
        self.assertEqual(teacher.infer_state(objective), state)
        self.assertEqual(captured["url"], "https://open.bigmodel.cn/api/paas/v4/chat/completions")
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertEqual(captured["payload"]["model"], "glm-5.3-flash")
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        self.assertNotIn("next_item", json.dumps(captured["payload"]))
        self.assertIn("history_item_0", captured["payload"]["messages"][1]["content"])

    def test_console_base_url_override(self):
        with patch.dict(os.environ, {"ZAI_API_BASE": "https://gateway.example/v4"}):
            teacher = ZhipuTeacher(api_key="test-key")
        self.assertEqual(teacher.base_url, "https://gateway.example/v4")

    def test_item_id_evidence_is_normalized_to_position(self):
        objective = {"history_items": ["1198"], "history_context": [],
                     "page_context": {"visible_items": [{"item_id": "1210"}], "page_version": "abc"},
                     "sequence_prior": [{"item_id": "1293"}]}
        result = ZhipuTeacher._normalize_evidence_ids(
            ["history_item_1198", "page_card_1210", "prior_item_1293", "page_version_abc"], objective)
        self.assertEqual(result, ["history_item_0", "page_card_0", "prior_item_0", "page_version_abc"])
