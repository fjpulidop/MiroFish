"""CAMEL backend for the text-only Claude Code transport."""

import asyncio
import json

from camel.models import BaseModelBackend
from camel.utils import BaseTokenCounter
from oasis import ActionType
from openai.types.chat import ParsedChatCompletion

from ..config import Config
from .claude_cli import ClaudeCLIError, complete


class LocalTokenBudget(BaseTokenCounter):
    """Conservative UTF-8 byte budget for CAMEL's local context pruning."""

    def count_tokens_from_messages(self, messages):
        return len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8", errors="replace")


class ClaudeOasisModel(BaseModelBackend):
    def __init__(self):
        super().__init__(Config.CLAUDE_CLI_MODEL, {"max_tokens": 32000})
        self._counter = LocalTokenBudget()

    @property
    def token_counter(self):
        return self._counter

    def _run(self, messages, response_format=None, tools=None):
        allowed = {action.value for action in ActionType}
        if any(tool.get("function", {}).get("name") not in allowed for tool in tools or []):
            raise ClaudeCLIError("Claude Code only accepts OASIS virtual actions.")
        if response_format is None:
            return complete(messages, tools=tools)
        if tools or not hasattr(response_format, "model_json_schema"):
            raise ClaudeCLIError("Claude Code cannot combine CAMEL structured output with virtual actions.")
        messages = [*messages, {"role": "user", "content": (
            "Return a JSON object following this response schema: "
            + json.dumps(response_format.model_json_schema())
        )}]
        response = complete(messages, response_format={"type": "json_object"})
        try:
            parsed = response_format.model_validate_json(response.choices[0].message.content)
        except ValueError as exc:
            raise ClaudeCLIError("Claude Code returned invalid CAMEL structured output.") from exc
        payload = response.model_dump()
        payload["choices"][0]["message"]["parsed"] = parsed
        return ParsedChatCompletion[response_format].model_validate(payload)

    async def _arun(self, messages, response_format=None, tools=None):
        return await asyncio.to_thread(self._run, messages, response_format, tools)


def make_environment(factory, **kwargs):
    env = factory(**kwargs)
    if Config.LLM_PROVIDER == "claude_cli":
        run_action = env._perform_llm_action

        async def checked_action(agent):
            # OASIS 0.2.5 returns agent exceptions as values and step()
            # discards all the values. Re-raise so the runner marks failure.
            result = await run_action(agent)
            if isinstance(result, Exception):
                raise ClaudeCLIError(f"Claude Code OASIS action failed: {result}") from result
            return result

        env._perform_llm_action = checked_action
    return env
