"""GPT-6.1 Terra calls through the OpenAI Responses API with structured output."""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_client(env_file=ROOT / ".env"):
    """Read OPENAI_API_KEY from a .env or secrets file and build a client."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(env_file)
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            f"OPENAI_API_KEY not found. Put a line OPENAI_API_KEY=... in {env_file} "
            "(it is git-ignored), or pass env_file= a secrets file outside version control."
        )
    return OpenAI(max_retries=5)  # the SDK retries 429/5xx with backoff


class Caller:
    """Callable used by the runner: call(system, user, schema) -> dict."""

    def __init__(self, client, model, reasoning_effort="none", temperature=0.0,
                 max_output_tokens=16000, min_interval_s=1.0):
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def __call__(self, system, user, schema, schema_name="answer"):
        from openai import BadRequestError

        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        kwargs = dict(
            model=self.model,
            instructions=system,
            input=user,
            text={"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
            max_output_tokens=self.max_output_tokens,
        )
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        start = time.monotonic()
        try:
            resp = self.client.responses.create(**kwargs)
        except BadRequestError as e:
            if "temperature" not in str(e).lower() or self.temperature is None:
                raise
            # The model rejects temperature: record that and run without it from now on.
            print(f"{self.model} rejected temperature; continuing without it.")
            self.temperature = None
            kwargs.pop("temperature")
            resp = self.client.responses.create(**kwargs)
        self._last = time.monotonic()
        usage = resp.usage
        return {
            "raw_text": resp.output_text,
            "latency_s": round(self._last - start, 3),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "status": resp.status,
            "response_id": resp.id,
        }
