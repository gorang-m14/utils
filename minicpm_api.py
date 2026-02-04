# utils/minicpm_api.py
import os
import re
import json
import time
import requests
from typing import Optional, Dict, Any, List


_DEFAULT_TIMEOUT_S = int(os.environ.get("MINICPM_TIMEOUT_S", "300"))
_DEFAULT_BASE_URL = os.environ.get("MINICPM_URL", "http://127.0.0.1:8001").rstrip("/")


def _post_form(
    url: str,
    data: Dict[str, Any],
    file_field: Optional[str] = None,
    file_path: Optional[str] = None,
    timeout_s: int = _DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    files = None
    f = None
    try:
        if file_field and file_path:
            f = open(file_path, "rb")
            files = {file_field: f}
        r = requests.post(url, data=data, files=files, timeout=timeout_s)
        r.raise_for_status()
        return r.json()
    finally:
        if f is not None:
            f.close()


class MiniCPMClient:
    """
    Client for your FastAPI server:

      POST /infer
        form: prompt (required), session_id (optional), image (optional file)

      POST /set_one_shot
        form: session_id, example_prompt, example_answer, example_image (optional file)

      POST /clear_session
        form: session_id
    """

    def __init__(self, base_url: str = _DEFAULT_BASE_URL, timeout_s: int = _DEFAULT_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.infer_url = f"{self.base_url}/infer"
        self.set_one_shot_url = f"{self.base_url}/set_one_shot"
        self.clear_url = f"{self.base_url}/clear_session"

    def infer(self, prompt: str, image_path: Optional[str] = None, session_id: str = "default") -> str:
        data = {"prompt": prompt, "session_id": session_id}
        if image_path:
            out = _post_form(self.infer_url, data, file_field="image", file_path=image_path, timeout_s=self.timeout_s)
        else:
            out = _post_form(self.infer_url, data, timeout_s=self.timeout_s)
        # server returns {"response": "..."} or {"error": "..."}
        if "error" in out:
            raise RuntimeError(f"MiniCPM /infer error: {out['error']}")
        return out.get("response", "")

    def set_one_shot(
        self,
        example_prompt: str,
        example_answer: str,
        example_image_path: Optional[str] = None,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        data = {
            "session_id": session_id,
            "example_prompt": example_prompt,
            "example_answer": example_answer,
        }
        if example_image_path:
            out = _post_form(
                self.set_one_shot_url, data, file_field="example_image", file_path=example_image_path, timeout_s=self.timeout_s
            )
        else:
            out = _post_form(self.set_one_shot_url, data, timeout_s=self.timeout_s)
        return out

    def clear(self, session_id: str = "default") -> Dict[str, Any]:
        out = _post_form(self.clear_url, {"session_id": session_id}, timeout_s=self.timeout_s)
        return out


_JSON_RE = re.compile(r"\{(?:[^{}]|(?R))*\}", re.DOTALL)


def extract_first_json_object(text: str) -> Dict[str, Any]:
    """
    Robust JSON object extraction from model text.
    - Strips code fences
    - Finds the first {...} block
    - Parses it as JSON
    """
    if not text:
        raise ValueError("Empty model output")

    s = text.strip()
    s = s.replace("```json", "").replace("```", "").strip()

    m = _JSON_RE.search(s)
    if not m:
        raise ValueError(f"No JSON object found in output: {s[:400]}")

    blob = m.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON: {e}; blob head: {blob[:200]}")
