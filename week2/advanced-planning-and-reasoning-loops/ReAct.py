# Create simple ReAct Agent using LangChain's `create_agent` factory function
import warnings
warnings.filterwarnings("ignore")

import random

from datetime import datetime, timedelta, timezone
from pprint import pprint
from typing import Literal

from dotenv import find_dotenv
from langchain.agents import create_agent
from langchain.tools import BaseTool, tool
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# ----------------------------
# 1. Define and Load settings
# ----------------------------
class Settings(BaseSettings):
    groq_api_key: SecretStr | None = None
    model_temperature: float = 0.0
    qroq_model_name: str = "openai/gpt-oss-120b"  # "llama-3.3-70b-versatile"
    ollama_model_name: str = "llama3.2:3b"
    use_groq: bool = True

    model_config = SettingsConfigDict(
        env_file=find_dotenv(".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()  # noqa


# ------------------------------------------
# 2. Create tools to be called by the agent
# ------------------------------------------
# Tool helpers
time_diffs: dict[str, int] = {
    "Abuja": 1, "Accra": 0, "Cairo": 2, "Dakar": 0, "Gaborone": 2, "Kigali": 2, "Nairobi": 3, "Praia": -1, "Pretoria": 2
}
TemperatureUnit = Literal["Celsius", "Fahrenheit"]

def generate_temperature(min_temp: float = 8, max_temp: float = 45) -> float:
    """ Generate random temperature value. """
    return round(random.uniform(min_temp, max_temp), 1)

def get_tools_info(tools_list: list[BaseTool]) -> dict[str, str]:
    """ Retrieve tools information from a list of tools. """
    tools_info = {}
    for t in tools_list:
        # Simplified description for demonstration
        tools_info[t.name] = f"{t.description} Args: {t.args}"
    return tools_info

def raise_invalid_location_exception(location: str) -> None:
    """ Raise a ValueError to flag an invalid location argument. """
    valid_locations = (f"'{location}'" for location in time_diffs.keys())
    raise ValueError(f"Invalid location `{location}`. Location must be one of {", ".join(valid_locations)}.")


# Tools definition
@tool()
def get_location_temperature(location: str, units: TemperatureUnit = "Celsius") -> str:
    """ Retrieve the temperature in a given African capital city. """
    if location not in time_diffs:
        raise_invalid_location_exception(location)
    ambient_temperature = generate_temperature()
    return f"The temperature in {location} is: {ambient_temperature} {units}"

@tool()
def get_local_datetime(offset_from_utc: int) -> datetime:
    """ Retrieve the current local datetime in a given timezone. """
    return datetime.now(tz=timezone(timedelta(hours=offset_from_utc)))

@tool()
def get_offset_from_utc(location: str) -> float:
    """ Get the time offset from UTC for the specified location. """
    if location not in time_diffs:
        raise_invalid_location_exception(location)
    return time_diffs[location]


# --------------------------
# 3. Define the ReAct agent
# --------------------------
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
tools = [get_location_temperature, get_local_datetime, get_offset_from_utc]

# Define the system prompt
system_prompt_template = """
You're a helpful assistant.
You have access to the following tools:
{tools}

- Whenever you receive a request from the user, your first step should be to outline a step-by-step plan for fulfilling 
  that request.
- Ensure that all the data contained in your responses are retrieved from the available tools.
- If you do not have access to a relevant tool to address the user's request, then inform the user politely about that
  constraint.
- Very importantly, all argument values to tool calls must either be contained in the user's request, or retrieved from
  prior tool calls; no guessing whatsoever.
"""

available_tools = get_tools_info(tools)
system_prompt = system_prompt_template.format(tools=available_tools)

# Create the agent graph
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)


# ------------------
# 4. Run the agent
# ------------------
locale = "Praia"
user_query = f"What's the current weather and time in {locale}?"
user_message = {"role": "user", "content": user_query}
response = agent.invoke({"messages": [user_message]})  # type: ignore[arg-type]

pprint(response)