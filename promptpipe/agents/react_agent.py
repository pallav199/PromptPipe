import json
import re
from typing import Any, List
from promptpipe.agents.base import BaseAgent
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.prompts.template import PromptTemplate
from promptpipe.tools.base import Tool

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
    
    It loops until the LLM returns a 'Final Answer'.
    """
    
    def __init__(self, llm: BaseLanguageModel, tools: List[Tool], max_iterations: int = 5):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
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
        
        for i in range(self.max_iterations):
            # 1. Format prompt
            prompt_str = self.prompt.format(
                tools_info=tools_info,
                tool_names=tool_names,
                input=question,
                agent_scratchpad=scratchpad
            )
            
            # 2. Call LLM
            llm_result = self.llm.invoke(prompt_str, **kwargs)
            text = llm_result.content
            
            # append the LLM's raw text to scratchpad
            scratchpad += text
            
            # 3. Parse action or final answer
            if "Final Answer:" in text:
                final_answer = text.split("Final Answer:")[-1].strip()
                return {"output": final_answer}
                
            # Regex to extract Action and Action Input
            action_match = re.search(r"Action:\s*(.*?)\n", text)
            action_input_match = re.search(r"Action Input:\s*(.*)", text)
            
            if action_match and action_input_match:
                action_name = action_match.group(1).strip()
                action_input_str = action_input_match.group(1).strip()
                
                try:
                    action_args = json.loads(action_input_str)
                    if action_name in self.tools:
                        observation = str(self.tools[action_name].invoke(action_args))
                    else:
                        observation = f"Error: Tool '{action_name}' not found."
                except json.JSONDecodeError:
                    observation = "Error: Action Input is not valid JSON."
                except Exception as e:
                    observation = f"Error executing tool: {e}"
                    
                # Append observation to scratchpad for the next loop
                scratchpad += f"\nObservation: {observation}\nThought: "
            else:
                # Malformed output, force a retry or stop
                scratchpad += "\nObservation: Error: Could not parse Action and Action Input. Please use the correct format.\nThought: "
                
        return {"output": "Agent stopped after reaching max iterations without a Final Answer."}
