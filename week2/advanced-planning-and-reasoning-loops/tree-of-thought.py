# Create simple Tree-of-Thought Agent using LangChain's `create_agent` factory function
import warnings
warnings.filterwarnings("ignore")

from pprint import pprint

import asyncio

from dotenv import find_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain.tools import BaseTool
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# ----------------------------
# 1. Define and Load settings
# ----------------------------
class Settings(BaseSettings):
    groq_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    model_temperature: float = 0.0
    qroq_model_name: str = "openai/gpt-oss-20b" # "llama-3.3-70b-versatile" # "openai/gpt-oss-120b"
    ollama_model_name: str = "llama3.2:3b"
    use_groq: bool = True
    max_search_results: int = 2

    model_config = SettingsConfigDict(
        env_file=find_dotenv(".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()  # noqa


# ---------------------------
# 2. Instantiate tools
# ---------------------------
def get_tools_info(tools_list: list[BaseTool]) -> dict[str, str]:
    """ Retrieve tools information from a list of tools. """
    tools_info = {}
    for t in tools_list:
        # Simplified description for demonstration
        tools_info[t.name] = f"{t.description} Args: {t.args}"
    return tools_info


if settings.tavily_api_key is not None:
    search_tool = TavilySearch(
        max_results=settings.max_search_results,
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
    )
else:
    raise ValueError("You need to specify a TAVILY API key")


# ------------------------------------
# 3. Define the Tree-of-Thought agent
# ------------------------------------
# Instantiate LLM
if settings.use_groq and settings.groq_api_key is not None:
    from langchain_groq import ChatGroq
    model = ChatGroq(
        model=settings.qroq_model_name,
        temperature=settings.model_temperature,
        api_key=settings.groq_api_key
    )
else:
    from langchain_ollama import ChatOllama
    model = ChatOllama(
        model=settings.ollama_model_name,
        temperature=settings.model_temperature,
    )

# Specify the tools available to the agent
tools = [search_tool]

# Define the Tree-of-Thought System Prompt
# This prompt forces the agent to explore multiple 'branches' of reasoning.
tot_system_prompt_template = """
You are a Tree-of-Thought agent.
The following research tools are available to you:
{tools}

To solve a complex problem:
1. Identify 3 distinct possible approaches (branches) to solve the problem.
2. For each identified approach:
   - Thoroughly evaluate its logic and feasibility.
   - Your evaluation should be based on reliable research sources.
   - Summarize your evaluation of the approach, and rank its feasibility on a scale of 1 to 5.
3. Based on your evaluation, select the best approach for solving the problem.
4. Provide the final detailed solution based on selected best approach.

Ensure that you cite your information sources - including their urls - in your response.
"""

available_tools = get_tools_info(tools)
tot_system_prompt = tot_system_prompt_template.format(tools=available_tools)

# Create the agent graph
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=tot_system_prompt
)


# -------------------
# 4. Run the agent
# -------------------
async def main():
    user_query = "How should we design a sustainable city on Mars?"
    user_message = HumanMessage(content=user_query)

    async for event in agent.astream({"messages": [user_message]}):  # noqa
        pprint(event)

        # Print the final report
        if "model" in event:
            event_messages = event["model"].get("messages", [])
            if len(event_messages) > 0 and isinstance(event_messages[0], AIMessage):
                response = getattr(event_messages[0], "content", "")
                if response.strip():
                    print("=" * 60)
                    print(f"Final Report\n\n{response}")

if __name__ == "__main__":
    asyncio.run(main())