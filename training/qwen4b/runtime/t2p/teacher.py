"""Zhipu AI OpenAI-compatible Chat Completions teacher adapter."""
import json
import os
import ssl
import time
from contextlib import contextmanager
from queue import SimpleQueue
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "teacher.json"


class ZhipuTeacher:
    def __init__(self, config_path=DEFAULT_CONFIG, api_key=None, transport=urlopen):
        self.config = json.loads(Path(config_path).read_text())
        if self.config["wire_api"] != "chat_completions":
            raise ValueError("Teacher adapter requires Chat Completions")
        self.api_key = api_key or os.getenv(self.config["env_key"]) or self._read_private_env(self.config["env_key"])
        if not self.api_key or self.api_key == "PLACEHOLDER":
            raise RuntimeError("Set %s before selecting --teacher zhipu" % self.config["env_key"])
        self.transport = transport
        base_url = self.config["base_url"]
        if not self.config.get("plain_chat"):
            base_url = os.getenv("ZAI_API_BASE", base_url)
        self.base_url = base_url.rstrip("/")

    @staticmethod
    def _read_private_env(name, filename=".env"):
        private = Path(__file__).resolve().parents[1] / filename
        if not private.is_file():
            return None
        for line in private.read_text().splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"\x27')
        return None

    def infer_state(self, objective, *, bind_preference_evidence=False):
        # The caller supplies only frozen prefix state; future labels are not accepted.
        groups = sorted({g for card in objective["history_context"] for g in card["groups"]} |
                        {g for card in objective["page_context"]["visible_items"] for g in card["groups"]})
        system = (
            "Infer a constrained hypothesis about the user's next content choice. "
            "Return only one JSON object with keys preference_profile, latent_intent, evidence_ids. "
            "preference_profile: at most three [group, HIGH|MEDIUM|LOW] pairs. "
            "latent_intent: {type: REVISIT|CONTINUE|EXPLORE|COMPARE|UNKNOWN, "
            "target_groups: at most three groups, confidence: HIGH|MEDIUM|LOW}. "
            "Use only groups in allowed_groups. evidence_ids must be copied exactly from "
            "allowed_evidence_ids; do not substitute item IDs for their positions. "
            "Never infer psychological facts. "
            "The true next item is not available; do not invent one."
        )
        if bind_preference_evidence:
            system += " For each preference group, cite a history item or visible page card belonging to that group."
        allowed_evidence_ids = self._allowed_evidence_ids(objective)
        payload = {
            "model": self.config["model"],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps({"objective_state": objective,
                                                                   "allowed_groups": groups,
                                                                   "allowed_evidence_ids": allowed_evidence_ids}, ensure_ascii=False)}],
            "stream": False,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        state = self._request_json(payload)
        evidence = state.get("evidence_ids", [])
        if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
            raise ValueError("Teacher evidence_ids must be an array of strings")
        state["evidence_ids"] = self._normalize_evidence_ids(evidence, objective)
        return state

    def infer_tendency(self, trajectory):
        from .policy import REFLECTION_INSTRUCTION, reflect_payload

        return self._request_json({
            "model": self.config["model"],
            "messages": [{"role": "system", "content": REFLECTION_INSTRUCTION},
                         {"role": "user", "content": json.dumps(reflect_payload(trajectory), ensure_ascii=False)}],
            "stream": False, "temperature": 0.1, "response_format": {"type": "json_object"},
        })

    def _request_json(self, payload):
        plain_chat = self.config.get("plain_chat", False)
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        if plain_chat:
            headers["User-Agent"] = "T2P-Agent/1.0"
            payload = {key: value for key, value in payload.items()
                       if key not in ("response_format", "stream")}
        elif self.config.get("model") == "glm-5.3-flash":
            payload = {**payload, "reasoning_effort": "low", "max_tokens": 2048}
        request = Request(self.base_url + "/chat/completions",
                          data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers=headers, method="POST")
        options = {"timeout": float(os.getenv("T2P_API_TIMEOUT", "120"))}
        ca_bundle = self.config.get("ca_bundle")
        if ca_bundle and Path(ca_bundle).is_file():
            options["context"] = ssl.create_default_context(cafile=ca_bundle)
        if plain_chat:
            body = self._gateway_response(request, options)
        else:
            try:
                with self.transport(request, **options) as response:
                    body = json.load(response)
            except HTTPError as error:
                detail = error.read(1000).decode("utf-8", errors="replace")
                raise RuntimeError("Zhipu teacher request failed with HTTP %s: %s" % (error.code, detail)) from error
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("Zhipu teacher response contains no choices")
        text = choices[0].get("message", {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Zhipu teacher response contains no text content")
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:].strip()
        if text.startswith("```"):
            text = text[3:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
        state = json.loads(text)
        if not isinstance(state, dict):
            raise ValueError("Teacher output must be a JSON object")
        return state

    def _gateway_response(self, request, options):
        # Retry transient failures on the same lane. Gateway error bodies and
        # authorization headers are never written to the replay artifacts.
        for attempt in range(3):
            try:
                with self.transport(request, **options) as response:
                    return json.load(response)
            except HTTPError as error:
                status = error.code
                error.close()
                if status not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise TeacherHTTPError(status) from None
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)

    def infer_action(self, objective, student_output=None):
        """Return teacher feedback for an on-policy student page.

        Contract: the teacher sees only the frozen objective and the student's
        proposed output; no isolated next-item label is included.  The result
        contains a legal preferred action, evidence IDs, and optional action
        probabilities for reverse-KL OPD.
        """
        legal = objective["page_context"]["legal_actions"]
        allowed = self._allowed_evidence_ids(objective)
        system = (
            "You are an on-policy GUI teacher. Inspect the frozen page and the "
            "student proposal, then return only JSON with preferred_action, "
            "evidence_ids, rationale, action_distribution. preferred_action must "
            "be copied exactly from legal_actions. action_distribution is an "
            "optional list of {action, probability}; probabilities should sum to 1. "
            "Never use a hidden future item or invent evidence."
        )
        payload = {"model": self.config["model"],
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": json.dumps({
                                    "objective_state": objective, "student_output": student_output,
                                    "legal_actions": legal, "allowed_evidence_ids": allowed}, ensure_ascii=False)}],
                   "stream": False, "temperature": 0.1, "response_format": {"type": "json_object"}}
        request = Request(self.base_url + "/chat/completions", data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
        options = {"timeout": float(os.getenv("T2P_API_TIMEOUT", "120"))}
        ca_bundle = self.config.get("ca_bundle")
        if ca_bundle and Path(ca_bundle).is_file(): options["context"] = ssl.create_default_context(cafile=ca_bundle)
        attempts = max(1, int(os.getenv("T2P_API_RETRIES", "3")))
        last_error = None
        for attempt in range(attempts):
            try:
                with self.transport(request, **options) as response: body = json.load(response)
                break
            except HTTPError as error:
                detail = error.read(1000).decode("utf-8", errors="replace")
                last_error = RuntimeError("Zhipu teacher action request failed with HTTP %s: %s" % (error.code, detail))
            except (TimeoutError, OSError) as error:
                last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 8))
        else:
            raise RuntimeError("Zhipu teacher action request failed after %d attempts: %s" % (attempts, last_error)) from last_error
        choices = body.get("choices") or []
        if not choices: raise ValueError("Teacher action response contains no choices")
        text = choices[0].get("message", {}).get("content", "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        response = json.loads(text)
        action = response.get("preferred_action")
        if action not in legal: raise ValueError("Teacher returned an illegal action")
        return {"action": action,
                "evidence_ids": self._normalize_evidence_ids(response.get("evidence_ids", []), objective),
                "rationale": response.get("rationale", ""),
                "action_distribution": response.get("action_distribution", [])}

    @staticmethod
    def _allowed_evidence_ids(objective):
        ids = ["history_item_%d" % index for index in range(len(objective["history_items"]))]
        ids.extend("page_card_%d" % index for index in range(len(objective["page_context"]["visible_items"])))
        ids.extend("prior_item_%d" % index for index in range(len(objective["sequence_prior"])))
        ids.append("page_version_" + objective["page_context"]["page_version"])
        return ids

    @staticmethod
    def _normalize_evidence_ids(evidence_ids, objective):
        """Convert item-ID citations to the schema's positional audit IDs."""
        history = {item: index for index, item in enumerate(objective["history_items"])}
        cards = {card["item_id"]: index for index, card in enumerate(objective["page_context"]["visible_items"])}
        prior = {candidate["item_id"]: index for index, candidate in enumerate(objective["sequence_prior"])}
        normalized = []
        for evidence_id in evidence_ids:
            for prefix, lookup in (("history_item_", history), ("page_card_", cards), ("prior_item_", prior)):
                if evidence_id.startswith(prefix):
                    suffix = evidence_id[len(prefix):]
                    if suffix in lookup:
                        evidence_id = prefix + str(lookup[suffix])
                    break
            if evidence_id not in normalized:
                normalized.append(evidence_id)
        return normalized



class TeacherHTTPError(RuntimeError):
    def __init__(self, status):
        super().__init__(f"Teacher request failed with HTTP {status}")
        self.status = status


class ParallelReplayTeacher:
    """Lend each distinct API key to one concurrent request at a time."""

    def __init__(self, config_path, key_names, transport=urlopen):
        keys = {}
        for name in key_names:
            value = os.getenv(name) or ZhipuTeacher._read_private_env(name, ".env.stage1")
            if value and value.strip() not in ("", "PLACEHOLDER"):
                keys[name] = value.strip()
        missing = [name for name in key_names if name not in keys]
        if missing:
            raise RuntimeError("Set the following keys in .env.stage1: " + ", ".join(missing))
        if len(set(keys.values())) != len(key_names):
            raise RuntimeError("The stage-one replay lanes require distinct API keys")
        self.workers = len(key_names)
        self.lanes = SimpleQueue()
        for key in keys.values():
            self.lanes.put(ZhipuTeacher(config_path, api_key=key, transport=transport))

    @contextmanager
    def _lane(self):
        teacher = self.lanes.get()
        try:
            yield teacher
        finally:
            self.lanes.put(teacher)

    def infer_state(self, *args, **kwargs):
        with self._lane() as teacher:
            return teacher.infer_state(*args, **kwargs)

    def infer_tendency(self, trajectory):
        with self._lane() as teacher:
            return teacher.infer_tendency(trajectory)
