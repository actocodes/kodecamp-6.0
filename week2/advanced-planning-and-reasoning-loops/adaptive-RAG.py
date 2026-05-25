# Create Adaptive RAG Agent using LangChain's `create_agent` factory function
import warnings
warnings.filterwarnings("ignore")

from pprint import pprint

import asyncio

from dotenv import find_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.tools.retriever import create_retriever_tool
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import OllamaEmbeddings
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
    embedding_model_name: str = "nomic-embed-text:latest"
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
# Helper functions
def get_tools_info(tools_list: list[BaseTool]) -> dict[str, str]:
    """ Retrieve tools information from a list of tools. """
    tools_info = {}
    for t in tools_list:
        # Simplified description for demonstration
        tools_info[t.name] = f"{t.description} Args: {t.args}"
    return tools_info

# Instantiate web search tool
if settings.tavily_api_key is not None:
    web_search_tool = TavilySearch(
        max_results=settings.max_search_results,
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
    )
else:
    raise ValueError("You need to specify a TAVILY API key")

# Setup retriever (Vector Database)
texts = [
    "Julius Nyerere was the first president of Tanzania.",
    "Tanzania was formed by the union of Tanganyika and Zanzibar in 1964.",
    "The CCM has been the dominant ruling party since independence."
]

embedding = OllamaEmbeddings(model=settings.embedding_model_name)
vectorstore = FAISS.from_texts(texts, embedding=embedding)
retriever = vectorstore.as_retriever()

# Convert document retriever into a tool
document_retrieval_tool = create_retriever_tool(
    retriever,
    name="search_tanzania_history",
    description="Searches and returns documents regarding about Tanzania's history and independence."
)


# ------------------------------------
# 3. Define the Adaptive RAG agent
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
tools = [document_retrieval_tool, web_search_tool]

# Define the Tree-of-Thought System Prompt
# This prompt forces the agent to explore multiple 'branches' of reasoning.
system_prompt_template = """
You are a helpful assistant. You specialize in answering questions grounded in verified facts.
The following tools are available for retrieving information:
{tools}

- If the user's query is complex, break it into simpler sub-queries, then generate responses to each of these sub-queries,
  followed by synthesizing these sub-query responses into a final draft.
- If a query is simple, answer from your internal knowledge.
- If a query is about a subject about which you have a dedicated tool, retrieve relevant information using that
  tool first, before answering
- If you do not have a dedicated tool for retrieving information about a query's subject, prioritize retrieving relevant
  information from the web, if any of the available tools provides web search capability.
- Always cite your information sources in your final response, including relevant verified urls if available.
- Before responding to the user, review your final draft to ensure that it correctly cites the information sources, and
  fully answer's the user's query; and that all the facts it mentions are actually contained in one or more of the 
  retrieved information sources.
- If the final draft fails any aspect of the review, repeat the process to address the observed shortcomings.
"""

available_tools = get_tools_info(tools)
system_prompt = system_prompt_template.format(tools=available_tools)

# Create the agent graph
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt,
)


# -------------------
# 4. Run the agent
# -------------------
async def main():
    user_query = "When was the union of Tanganyika and Zanzibar, and who is the current president of Tanzania?"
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