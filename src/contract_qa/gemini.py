"""Gemini client for the agent loop (google-genai function calling). Needs GEMINI_API_KEY in this repo's .env.

- Tool schemas are converted to what Gemini reads: $refs inlined, const -> one-value enum (Gemini ignores const,
  as the extractor's schema.py notes), oneOf -> anyOf, no discriminator. The answer kinds become required, so the
  model can't leave out the tag the scorer's validation needs.
- Function calling mode ANY: every turn is a tool call, so the conversation ends with final_answer, not prose.
- The model's own Content objects are kept in the history (they carry thought signatures that must be sent back).
- 429 and 5xx are retried with waits, as in the extractor's run_extraction.py; so are dropped connections and
  timeouts (the transport's network, timeout and protocol errors), which once stopped a run at its 56th call.
- With a Budget, every request is checked against the run's cost limit first and its cost is counted after.
- Every request attempt, retries included, is one line in the local call log (usage_log), for the daily quota.
"""

import copy
import os
import time

from google import genai
from google.genai import errors, types

try:  # google-genai's transport: the httpx2 fork here, httpx elsewhere
    import httpx2 as _http
except ImportError:  # pragma: no cover
    import httpx as _http

from contract_qa import usage_log
from contract_qa.agent import ToolCall, Turn
from contract_qa.budget import Budget

DEFAULT_MODEL = "gemini-3.5-flash-lite"
RETRY_CODES = (429, 500, 502, 503, 504)
RETRY_WAITS = (10, 30, 60, 120)
TRANSIENT_ERRORS = (_http.TimeoutException, _http.NetworkError, _http.RemoteProtocolError)
DROP_KEYS = {"title", "discriminator", "default", "exclusiveMinimum", "exclusiveMaximum"}


def gemini_schema(schema: dict) -> dict:
    """A JSON schema Gemini's function declarations read: no $ref/$defs, const, oneOf or discriminator."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(copy.deepcopy(defs[node["$ref"].rsplit("/", 1)[-1]]))
        out = {}
        for k, v in node.items():
            if k in DROP_KEYS or k == "$defs":
                continue
            if k == "const":
                out["enum"] = [v]
                out.setdefault("type", "string")
            elif k == "oneOf":
                out["anyOf"] = walk(v)
            elif k == "properties":
                out[k] = {name: walk(p) for name, p in v.items()}
            else:
                out[k] = walk(v)
        props = node.get("properties", {})
        tags = [name for name, p in props.items() if "const" in p]
        if tags:
            out["required"] = sorted(set(out.get("required", [])) | set(tags))
        return out

    return walk(schema)


class GeminiConversation:
    def __init__(self, client: "GeminiClient", config: types.GenerateContentConfig, question: str):
        self.client, self.config = client, config
        self.contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

    def generate(self) -> Turn:
        response = self.client.generate(self.contents, self.config)
        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate else None
        finish = str(candidate.finish_reason.value) if candidate and candidate.finish_reason else None
        if content is not None:
            self.contents.append(content)
        parts = (content.parts or []) if content else []
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {}), p.function_call.id)
                 for p in parts if p.function_call]
        text = "".join(p.text for p in parts if p.text and not p.thought) or None
        u = response.usage_metadata
        usage = {"input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
                 "thinking_tokens": u.thoughts_token_count or 0} if u else {}
        return Turn(calls, text, usage, finish)

    def send(self, results: list[tuple[ToolCall, dict]], note: str | None = None) -> Turn:
        parts = [types.Part.from_function_response(name=call.name, response=result, id=call.id)
                 for call, result in results]
        if note:
            parts.append(types.Part.from_text(text=note))
        self.contents.append(types.Content(role="user", parts=parts))
        return self.generate()


class GeminiClient:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, sleep: float = 0.0,
                 budget: Budget | None = None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in this repo's .env)")
        self.model, self.sleep, self.budget = model, sleep, budget
        self.client = genai.Client(api_key=key)

    def _request(self, contents, config) -> types.GenerateContentResponse:
        """One request attempt (the SDK itself doesn't retry by default), logged whatever its outcome."""
        try:
            response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        except BaseException as e:  # also Ctrl-C while waiting: the request was sent
            usage_log.record(self.model, e)
            raise
        usage_log.record(self.model)
        return response

    def generate(self, contents, config) -> types.GenerateContentResponse:
        if self.budget:
            self.budget.check()
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                response = self._request(contents, config)
                if self.budget:
                    self.budget.add(response.usage_metadata)
                if self.sleep:
                    time.sleep(self.sleep)
                return response
            except (errors.APIError, *TRANSIENT_ERRORS) as e:
                retryable = not isinstance(e, errors.APIError) or e.code in RETRY_CODES
                if not retryable or attempt == len(RETRY_WAITS):
                    raise
                time.sleep(RETRY_WAITS[attempt])
        raise AssertionError("unreachable")

    def start(self, system: str, question: str, tools: list[dict]) -> tuple[GeminiConversation, Turn]:
        declarations = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                  parameters_json_schema=gemini_schema(t["parameters"]))
                        for t in tools]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        conv = GeminiConversation(self, config, question)
        return conv, conv.generate()
