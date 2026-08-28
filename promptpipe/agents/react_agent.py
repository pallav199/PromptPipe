import asyncio
import concurrent.futures
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

from promptpipe.agents.base import BaseAgent
from promptpipe.core.exceptions import LLMFrameworkError
from promptpipe.core.language_model import BaseLanguageModel
from promptpipe.parsers.json_parser import extract_json
from promptpipe.prompts.template import PromptTemplate
from promptpipe.tools.base import Tool

logger = logging.getLogger(__name__)

REACT_PROMPT_TEMPLATE = """
Answer the following questions as best you can. You have access to the following tools:

{{ tools_info }}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{{ tool_names }}]
Action Input: the input to the action (must be a valid JSON dictionary matching the tool's schema)
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{ input }}
Thought: {{ agent_scratchpad }}
"""


class ReActAgent(BaseAgent):
    """An agent that uses the ReAct (Reasoning + Acting) framework.

    It loops until the LLM returns a 'Final Answer', with guardrails for real
    workloads: ``max_iterations`` bounds LLM calls, ``max_observation_chars``
    keeps one huge tool output from blowing the context window, and
    ``tool_timeout`` stops a hanging tool from stalling the loop forever.
    """

    def __init__(
        self,
        llm: BaseLanguageModel,
        tools: list[Tool],
        max_iterations: int = 5,
        max_observation_chars: int = 2000,
        tool_timeout: float | None = 30.0,
    ):
        """Initialize the agent.

        Args:
            llm: The language model driving the loop.
            tools: The tools the agent may call.
            max_iterations: Hard cap on LLM calls per invocation.
            max_observation_chars: Observations longer than this are truncated
                before entering the scratchpad. 0 disables truncation.
            tool_timeout: Seconds to wait on a tool call before feeding a
                timeout error back as an observation. None disables the cap.
        """
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if max_observation_chars < 0:
            raise ValueError(
                f"max_observation_chars must be >= 0, got {max_observation_chars}"
            )
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError(f"tool_timeout must be > 0, got {tool_timeout}")

        self.llm = llm
        self.tools = {getattr(tool, "name", str(tool)): tool for tool in tools}
        self.max_iterations = max_iterations
        self.max_observation_chars = max_observation_chars
        self.tool_timeout = tool_timeout
        self.prompt = PromptTemplate(REACT_PROMPT_TEMPLATE)

    def _format_tools_info(self) -> str:
        info = []
        for name, tool in self.tools.items():
            schema_model = getattr(tool, "args_schema", None)
            if schema_model is not None and hasattr(schema_model, "model_json_schema"):
                schema = schema_model.model_json_schema()
                props = schema.get("properties", {})
            else:
                props = {}
            desc = getattr(tool, "description", "")
            info.append(f"- {name}: {desc} | args: {json.dumps(props)}")
        return "\n".join(info)

    @staticmethod
    def _extract_question(input_data: str | dict[str, Any]) -> str:
        if isinstance(input_data, str):
            return input_data
        if isinstance(input_data, dict):
            for key in ("input", "question", "query", "prompt"):
                val = input_data.get(key)
                if isinstance(val, str):
                    return val
            return next((v for v in input_data.values() if isinstance(v, str)), "")
        return str(input_data)

    def invoke(self, input_data: str | dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Execute the ReAct loop synchronously."""
        question = self._extract_question(input_data)
        scratchpad = ""

        tools_info = self._format_tools_info()
        tool_names = ", ".join(self.tools.keys())

        for iteration in range(1, self.max_iterations + 1):
            logger.debug(
                "ReAct iteration %d/%d (question: %.80s)",
                iteration,
                self.max_iterations,
                question,
            )

            # 1. Format prompt
            prompt_str = self.prompt.format(
                tools_info=tools_info,
                tool_names=tool_names,
                input=question,
                agent_scratchpad=scratchpad,
            )

            # 2. Call LLM
            llm_result = self.llm.invoke(prompt_str, **kwargs)
            text = llm_result.content

            # append the LLM's raw text to scratchpad
            scratchpad += text

            # 3. Parse action or final answer
            if "Final Answer:" in text:
                return {"output": text.split("Final Answer:")[-1].strip()}

            parsed = self._parse_action(text)
            if parsed is None:
                # Malformed output, force a retry or stop
                scratchpad += (
                    "\nObservation: Error: Could not parse Action and Action Input. "
                    "Please use the correct format.\nThought: "
                )
                continue

            action_name, action_args = parsed
            if action_name not in self.tools:
                observation = f"Error: Tool '{action_name}' not found."
            else:
                observation = self._execute_tool(
                    self.tools[action_name], action_name, action_args
                )

            # Append observation to scratchpad for the next loop
            scratchpad += f"\nObservation: {self._truncate(observation)}\nThought: "

        logger.warning(
            "ReAct agent stopped after %d iterations without a Final Answer.",
            self.max_iterations,
        )
        return {
            "output": "Agent stopped after reaching max iterations without a Final Answer."
        }

    async def ainvoke(
        self, input_data: str | dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Execute the ReAct loop asynchronously without blocking worker threads."""
        question = self._extract_question(input_data)
        scratchpad = ""

        tools_info = self._format_tools_info()
        tool_names = ", ".join(self.tools.keys())

        for iteration in range(1, self.max_iterations + 1):
            logger.debug(
                "Async ReAct iteration %d/%d (question: %.80s)",
                iteration,
                self.max_iterations,
                question,
            )

            # 1. Format prompt
            prompt_str = self.prompt.format(
                tools_info=tools_info,
                tool_names=tool_names,
                input=question,
                agent_scratchpad=scratchpad,
            )

            # 2. Call LLM asynchronously
            llm_result = await self.llm.ainvoke(prompt_str, **kwargs)
            text = llm_result.content

            # append the LLM's raw text to scratchpad
            scratchpad += text

            # 3. Parse action or final answer
            if "Final Answer:" in text:
                return {"output": text.split("Final Answer:")[-1].strip()}

            parsed = self._parse_action(text)
            if parsed is None:
                # Malformed output, force a retry or stop
                scratchpad += (
                    "\nObservation: Error: Could not parse Action and Action Input. "
                    "Please use the correct format.\nThought: "
                )
                continue

            action_name, action_args = parsed
            if action_name not in self.tools:
                observation = f"Error: Tool '{action_name}' not found."
            else:
                observation = await self._aexecute_tool(
                    self.tools[action_name], action_name, action_args
                )

            # Append observation to scratchpad for the next loop
            scratchpad += f"\nObservation: {self._truncate(observation)}\nThought: "

        logger.warning(
            "ReAct agent stopped after %d iterations without a Final Answer.",
            self.max_iterations,
        )
        return {
            "output": "Agent stopped after reaching max iterations without a Final Answer."
        }

    async def astream(
        self, input_data: str | dict[str, Any], **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """Async streaming: awaits the full ReAct loop and yields the final result dict."""
        result = await self.ainvoke(input_data, **kwargs)
        yield result

    def _parse_action(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract (tool name, args) from an LLM turn.

        Action Input may span multiple lines (models routinely emit pretty-
        printed JSON), so everything after the colon up to the next
        Observation line is treated as the JSON payload. Returns None when no
        usable Action/Action Input pair is present.
        """
        action_match = re.search(r"Action\s*:\s*(.*?)(?:\r?\n|$)", text, re.IGNORECASE)
        marker_match = re.search(r"Action Input\s*:\s*", text, re.IGNORECASE)
        if not action_match or not marker_match:
            return None

        action_name = action_match.group(1).strip()
        if not action_name:
            return None

        payload = text[marker_match.end() :]
        payload = re.split(
            r"\r?\n\s*Observation:", payload, maxsplit=1, flags=re.IGNORECASE
        )[0].strip()
        # Models sometimes fence multi-line JSON; unwrap if so.
        fenced = re.match(r"```(?:json)?\s*(.*?)\s*```", payload, re.DOTALL)
        if fenced:
            payload = fenced.group(1).strip()

        try:
            try:
                action_args = json.loads(payload)
            except json.JSONDecodeError:
                # Tolerates prose around the JSON (see extract_json).
                action_args = extract_json(payload)
        except (json.JSONDecodeError, LLMFrameworkError):
            return None

        return action_name, action_args if isinstance(action_args, dict) else {}

    def _execute_tool(
        self,
        tool: Tool,
        name: str | dict[str, Any],
        args: dict[str, Any] | None = None,
    ) -> str:
        """Run one tool call synchronously, converting every failure mode into an observation.

        Tool failures must become observations, never crash the loop.
        """
        if isinstance(name, dict):
            actual_args = name
            tool_name = getattr(tool, "name", "tool")
        else:
            actual_args = args if args is not None else {}
            tool_name = name

        try:
            if self.tool_timeout is None:
                return str(tool.invoke(actual_args))
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(tool.invoke, actual_args)
            try:
                return str(future.result(timeout=self.tool_timeout))
            except concurrent.futures.TimeoutError:
                logger.warning(
                    "Tool '%s' timed out after %ss", tool_name, self.tool_timeout
                )
                future.cancel()
                return (
                    f"Error: tool '{tool_name}' timed out after {self.tool_timeout}s."
                )
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("Tool '%s' failed: %s", tool_name, e)
            return f"Error executing tool: {e}"

    async def _aexecute_tool(
        self,
        tool: Tool,
        name: str | dict[str, Any],
        args: dict[str, Any] | None = None,
    ) -> str:
        """Run one tool call asynchronously, converting every failure mode into an observation.

        Uses asyncio.wait_for and awaits tool.ainvoke without allocating ThreadPoolExecutors.
        """
        if isinstance(name, dict):
            actual_args = name
            tool_name = getattr(tool, "name", "tool")
        else:
            actual_args = args if args is not None else {}
            tool_name = name

        try:
            if hasattr(tool, "ainvoke"):
                coro = tool.ainvoke(actual_args)
            else:
                coro = asyncio.to_thread(tool.invoke, actual_args)

            if self.tool_timeout is None:
                res = await coro
                return str(res)
            try:
                res = await asyncio.wait_for(coro, timeout=self.tool_timeout)
                return str(res)
            except TimeoutError:
                logger.warning(
                    "Tool '%s' timed out after %ss", tool_name, self.tool_timeout
                )
                return (
                    f"Error: tool '{tool_name}' timed out after {self.tool_timeout}s."
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("Tool '%s' failed: %s", tool_name, e)
            return f"Error executing tool: {e}"

    def _truncate(self, observation: str) -> str:
        """Cap an observation's length before it enters the context window."""
        limit = self.max_observation_chars
        if not limit or len(observation) <= limit:
            return observation
        dropped = len(observation) - limit
        return f"{observation[:limit]}... [truncated {dropped} chars]"
