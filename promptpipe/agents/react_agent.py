import concurrent.futures
import json
import logging
import re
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
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
        self.max_observation_chars = max_observation_chars
        self.tool_timeout = tool_timeout
        self.prompt = PromptTemplate(REACT_PROMPT_TEMPLATE)

    def _format_tools_info(self) -> str:
        info = []
        for name, tool in self.tools.items():
            schema = tool.args_schema.model_json_schema()
            # simplified schema dump for the prompt
            props = schema.get("properties", {})
            info.append(f"- {name}: {tool.description} | args: {json.dumps(props)}")
        return "\n".join(info)

    def invoke(self, input_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Execute the ReAct loop."""
        question = input_data.get("input", "")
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
                scratchpad += "\nObservation: Error: Could not parse Action and Action Input. Please use the correct format.\nThought: "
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

    def _parse_action(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """Extract (tool name, args) from an LLM turn.

        Action Input may span multiple lines (models routinely emit pretty-
        printed JSON), so everything after the colon up to the next
        Observation line is treated as the JSON payload. Returns None when no
        usable Action/Action Input pair is present.
        """
        action_match = re.search(r"Action:\s*(.*?)\n", text)
        marker_index = text.find("Action Input:")
        if not action_match or marker_index == -1:
            return None

        action_name = action_match.group(1).strip()

        payload = text[marker_index + len("Action Input:") :]
        payload = re.split(r"\n\s*Observation:", payload, maxsplit=1)[0].strip()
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

    def _execute_tool(self, tool: Tool, name: str, args: dict[str, Any]) -> str:
        """Run one tool call, converting every failure mode into an observation.

        Tool failures must become observations, never crash the loop.
        """
        try:
            if self.tool_timeout is None:
                return str(tool.invoke(args))
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(tool.invoke, args)
            try:
                return str(future.result(timeout=self.tool_timeout))
            except concurrent.futures.TimeoutError:
                logger.warning("Tool '%s' timed out after %ss", name, self.tool_timeout)
                future.cancel()
                return f"Error: tool '{name}' timed out after {self.tool_timeout}s."
            finally:
                pool.shutdown(wait=False)
        except Exception as e:  # noqa: BLE001
            logger.warning("Tool '%s' failed: %s", name, e)
            return f"Error executing tool: {e}"

    def _truncate(self, observation: str) -> str:
        """Cap an observation's length before it enters the context window."""
        limit = self.max_observation_chars
        if not limit or len(observation) <= limit:
            return observation
        dropped = len(observation) - limit
        return f"{observation[:limit]}... [truncated {dropped} chars]"
