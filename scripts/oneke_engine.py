"""Shared OneKE setup: import fixes, local Ollama engine, article extraction.

Six upstream problems are worked around here, all discovered by running it:

1. `src/models/llm_def.py` hardcodes a development proxy
   (`http_proxy=http://127.0.0.1:7890`) at import time. Nothing listens there,
   so every HTTP request fails with "Connection refused" — including requests
   to a local model server. We clear the variables after import and also give
   the OpenAI client an httpx client with `trust_env=False`.

2. `src/run.py` returns early unless the config has a `construct:` section, so
   the documented `--config` path performs no extraction at all. OneKE's own
   `examples/config/EE.yaml` has no such section. We therefore drive the
   `Pipeline` API directly, as `examples/example.py` does.

3. `LocalServer` hardcodes `max_tokens=1024`. A reasoning model spends that
   budget thinking and returns empty content, which makes OneKE crash in
   `extract_json_dict` on a None. We make the budget configurable and reject
   empty responses explicitly.

4. `utils.process.extract_json_dict` runs the model's JSON through
   `.encode('utf-8').decode('unicode_escape')`, which turns every non-ASCII
   character into mojibake: `चरस` becomes `à¤\\x9aà¤°à¤¸`, `₹` becomes `â\\x82¹`.
   Half the corpus is Hindi. We replace it with a version that parses the JSON
   as-is and only falls back to the original on failure.

6. The same function only matches `{...}` objects and keeps the last one. Models
   answer EE with a bare list of events, so all but the last event were
   dropped: in the first pilots, 57 and 62 events came back from the models and
   20 survived. The replacement decodes the whole first JSON value.

5. `Pipeline.get_extract_result` overwrites the caller's instruction for EE
   with the config default ("Extract the Events in the given text."), so a
   custom instruction never reaches the model. We set that default instead.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

_IN_CONTAINER = Path("/app").is_dir()
DEFAULT_ONEKE_HOME = Path(os.environ.get(
    "ONEKE_HOME", "/opt/OneKE" if _IN_CONTAINER else Path.home() / "Desktop" / "OneKE"))
DEFAULT_BASE_URL = os.environ.get(
    "ONEKE_BASE_URL",
    "http://host.docker.internal:11434/v1" if _IN_CONTAINER else "http://127.0.0.1:11434/v1")
# Production model: cleaner fields than qwen2.5-coder:3b and finds distinct
# events in one article (README_oneke.md, "Choice of model").
DEFAULT_MODEL = "qwen2.5:7b-instruct"

PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "all_proxy", "ALL_PROXY")

# Same pattern OneKE uses to find the outermost JSON object in a response.
_JSON_OBJECT_RE = re.compile(r'\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\})*)*\})*)*\}')


def load_oneke(oneke_home: Path = DEFAULT_ONEKE_HOME):
    """Import OneKE's Pipeline, undoing the proxy it sets at import time and
    replacing its Unicode-mangling JSON parser."""
    src = Path(oneke_home) / "src"
    if not src.is_dir():
        raise SystemExit(
            f"OneKE not found at {oneke_home}.\n"
            f"  git clone --depth 1 https://github.com/zjunlp/OneKE.git {oneke_home}")
    sys.path.insert(0, str(src))
    before = {k: os.environ.get(k) for k in PROXY_VARS}
    from models import LocalServer          # noqa: E402  (sets the proxy)
    from pipeline import Pipeline           # noqa: E402
    for key in PROXY_VARS:
        if os.environ.get(key) != before[key]:
            os.environ.pop(key, None)       # only undo what OneKE added
    _patch_json_parser()
    return LocalServer, Pipeline


def first_json_value(text: str):
    """The first complete JSON object or array in `text`, or None.

    Models usually answer EE with a bare list of events. OneKE's regex only
    sees `{...}` objects and keeps the last one, so a list of four events came
    back as just the fourth. Decoding from the first `[` or `{` keeps them all.
    """
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch in "[{":
            try:
                value, _ = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None


def _patch_json_parser() -> None:
    """Swap OneKE's extract_json_dict everywhere it was star-imported."""
    process = sys.modules["utils.process"]
    original = process.extract_json_dict

    def extract_json_dict(text):
        """Parse the model reply into a dict: the first JSON value, else the last {...} block."""
        if isinstance(text, dict) or not isinstance(text, str):
            return original(text)
        parsed = first_json_value(text)
        if parsed is None:
            matches = _JSON_OBJECT_RE.findall(text)
            if not matches:
                return text
            try:
                parsed = json.loads(matches[-1])
            except json.JSONDecodeError:
                return original(text)
        parsed = process.remove_empty_values(parsed)
        return "No valid information found." if parsed is None else parsed

    for module in list(sys.modules.values()):
        if getattr(module, "extract_json_dict", None) is original:
            module.extract_json_dict = extract_json_dict


def set_ee_instruction(instruction: str) -> None:
    """Make OneKE send our instruction for EE instead of its default."""
    sys.modules["utils.process"].config["agent"]["default_ee"] = instruction


def oneke_commit(oneke_home: Path = DEFAULT_ONEKE_HOME) -> str:
    """The OneKE commit in use, for the run report."""
    if os.environ.get("ONEKE_COMMIT"):
        return os.environ["ONEKE_COMMIT"]
    try:
        return subprocess.run(["git", "-C", str(oneke_home), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_engine(LocalServer, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL,
                max_tokens=3000, timeout=900):
    """A LocalServer pointed at a local OpenAI-compatible server.

    Every prompt/response pair is appended to `engine.calls`, so the caller
    can keep the model's raw text alongside OneKE's parsed result.
    """
    import httpx
    from openai import OpenAI

    class OllamaEngine(LocalServer):
        """OneKE model wrapper that calls a local Ollama server (OpenAI-compatible API).

        Uses temperature 0.2, ignores proxy settings and records every prompt and reply.
        """
        def __init__(self):
            super().__init__(model_name_or_path=model, base_url=base_url)
            self.name = self.model = model
            self.max_tokens = max_tokens
            self.calls: list[dict] = []
            self.client = OpenAI(
                api_key="ollama", base_url=base_url, max_retries=2,
                http_client=httpx.Client(trust_env=False, timeout=timeout))

        def get_chat_response(self, prompt):
            """Send one prompt and return the reply text; raise if the reply is empty."""
            response = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                stream=False, temperature=0.2, max_tokens=self.max_tokens)
            content = response.choices[0].message.content
            self.calls.append({"prompt": prompt, "response": content,
                               "finish_reason": response.choices[0].finish_reason})
            if not content:
                # A reasoning model that exhausted max_tokens on its thinking.
                raise RuntimeError(
                    f"{self.model} returned empty content "
                    f"(finish_reason={response.choices[0].finish_reason}). "
                    f"Raise --max-tokens or use a non-reasoning model.")
            return content

    return OllamaEngine()


def event_constraint(schema: dict) -> dict:
    """Schema YAML -> OneKE's {event_type: [arguments]} constraint."""
    return {k: list(v) for k, v in schema["event_types"].items()}
