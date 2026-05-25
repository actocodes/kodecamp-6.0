# Create simple Self-Correcting Agent using LangChain's `create_agent` factory function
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
    qroq_model_name: str = "openai/gpt-oss-120b"  # "llama-3.3-70b-versatile"
    ollama_model_name: str = "llama3.2:3b"
    use_groq: bool = True
    max_search_results: int = 3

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
# 3. Define the self-correcting agent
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

# Define the system prompt
system_prompt_template = """
You are a seasoned research writer.
The following tools are available for retrieving information:
{tools}

Synthesize the relevant retrieved information into a concise report.
If your search does not yield suitable results for drafting your report, try searching again with a modified search query
- Your report must only include information from reputable sources.
- Ensure that you cite the information sources.
- Include the url(s) to the source(s) in your list of references, if available.
- Before outputting your report, ensure that you review it for correctness and relevance to the user's query
- If the current draft of the report does not meet any of the above specifications, try to determine whether the issue is
from the search results that formed the basis of the report, or from your synthesis of those search reports.
- If you determine that the issue if from the search results, then search again with a modified query.
- If, on the other hand, the issue is from your synthesis, then redraft the report, ensuring it meets all specifications.
"""

available_tools = get_tools_info(tools)
system_prompt = system_prompt_template.format(tools=available_tools)

# Create the agent graph
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)


# -------------------
# 4. Run the agent
# -------------------
async def main():
    user_query = "What are the latest developments in AI as of December 2025?"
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