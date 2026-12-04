import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class ProviderError(RuntimeError):
    pass


class OpenAIResponsesProvider:
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        endpoint: str = "https://api.openai.com/v1/responses",
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.api_key:
            raise ProviderError(
                "OPENAI_API_KEY saknas. Sätt miljövariabeln innan du kör bedömningen."
            )

    def judge(
        self,
        instructions: str,
        input_text: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "store": False,
            "reasoning": {"effort": "low"},
            "instructions": instructions,
            "input": input_text,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "tt_text_assessment",
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer {}".format(self.api_key),
                "Content-Type": "application/json",
            },
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                return json.loads(_extract_output_text(raw))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:2000]
                last_error = ProviderError(
                    "OpenAI API svarade med HTTP {}: {}".format(error.code, detail)
                )
                if error.code not in (408, 409, 429) and error.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = ProviderError("Kunde inte läsa modellsvar: {}".format(error))

            if attempt < self.max_retries:
                time.sleep(2 ** attempt)

        raise last_error or ProviderError("Okänt fel från modellleverantören.")


def _extract_output_text(response: Dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]

    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                return content["text"]
    raise ProviderError("Modellsvaret saknade output_text.")

