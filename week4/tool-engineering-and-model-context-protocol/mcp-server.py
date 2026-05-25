# MCP Server using FastMCP
import asyncio
import logging
import random
from datetime import datetime, timedelta, timezone
from typing import Literal
from fastmcp import Context, FastMCP
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import PlainTextResponse

# ---------------------
# 1. Set up logging
# ---------------------

# Logs will be written to the console
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ----------------------
# 2. Initialize FastMCP
# ----------------------

mcp = FastMCP("AfricanCityInfo")


# Add custom health check endpoint
@mcp.custom_route("/health", methods=["GET"])
async def health_check(_: Request) -> PlainTextResponse:
    return PlainTextResponse("OK")


# ----------------------------
# 3. Shared Data & Helpers
# ----------------------------

time_diffs: dict[str, int] = {
    "Abuja": 1, "Accra": 0, "Cairo": 2, "Dakar": 0, "Gaborone": 2, "Kigali": 2, "Nairobi": 3, "Praia": -1, "Pretoria": 2
}

# Mock RAG data for Resources
CITY_DESCRIPTIONS = {
    "Nairobi": "Known as the 'Green City in the Sun', Nairobi is a global hub for tech and culture.",
    "Cairo": "A sprawling capital set on the Nile River, famous for its ancient history and the Giza pyramids.",
    "Praia": "The capital of Cape Verde, located on the southern coast of Santiago island.",
    "Abuja": "A planned city known for its modern architecture and the impressive Zuma Rock."
}

TemperatureUnit = Literal["Celsius", "Fahrenheit"]


def generate_temperature(min_temp: float = 8, max_temp: float = 45) -> float:
    return round(random.uniform(min_temp, max_temp), 1)


def validate_location(location: str):
    if location not in time_diffs:
        valid_locations = ", ".join(time_diffs.keys())
        raise ValueError(f"Invalid location '{location}'. Must be one of: {valid_locations}")


# ----------------------------
# 4. Define MCP Resources
# ----------------------------

@mcp.resource("city://list")
def list_supported_cities() -> str:
    """Provides a simple list of all supported African cities in this server."""
    return "\n".join(time_diffs.keys())


@mcp.resource("city://{city_name}/description")
def get_city_description(city_name: str) -> str:
    """Provides a brief mock-RAG description of the specified city."""
    try:
        validate_location(city_name)
    except ValueError as e:
        logging.error(f"Description requested for unsupported city '{city_name}'.")
        return str(e)

    return CITY_DESCRIPTIONS.get(
        city_name,
        f"No detailed record found for {city_name}, though it is a supported capital city."
    )


# ----------------------------
# 4. Define MCP Prompts
# ----------------------------

@mcp.prompt()
def create_travel_brief(city_name: str) -> str:
    """Create a standardized travel briefing for a specific African capital."""
    try:
        validate_location(city_name)
    except ValueError as e:
        logging.error(f"Prompt requested for unsupported city '{city_name}'.")
        return str(e)

    return f"""
    Please provide a comprehensive travel brief for {city_name}.
    1. Use your tools to get the current time and temperature.
    2. Access the city description resource (city://{city_name}/description) for context.
    3. Summarize the information for a business traveler who needs to know if they 
       should pack a coat or start their meetings immediately based on the local time.
    """


# ----------------------------
# 5. Define MCP Tools
# ----------------------------

@mcp.tool()
def get_location_temperature(city_name: str, units: TemperatureUnit = "Celsius") -> str:
    """Retrieve the temperature in a given African capital city."""
    logger.info(f"Generating a random temperature for {city_name}")
    try:
        validate_location(city_name)
    except ValueError as e:
        logging.error(f"Temperature requested for unsupported city '{city_name}'.")
        return str(e)

    ambient_temperature = generate_temperature()
    return f"The temperature in {city_name} is: {ambient_temperature} {units}"


@mcp.tool()
def get_offset_from_utc(city_name: str) -> float | str:
    """Get the time offset from UTC for the specified African capital city name."""
    try:
        validate_location(city_name)
    except ValueError as e:
        logging.error(f"Time offset from UTC requested for unsupported city '{city_name}'.")
        return str(e)
    return float(time_diffs[city_name])


@mcp.tool()
def get_local_datetime_by_offset(offset_from_utc: float) -> str:
    """Retrieve the current local datetime in a given timezone offset."""
    dt = datetime.now(tz=timezone(timedelta(hours=offset_from_utc)))
    return f"The current date and time for {offset_from_utc} difference from UTC is {dt.strftime('%Y-%m-%d %H:%M:%S')}"


@mcp.tool()
def get_local_datetime_by_city(city_name: str) -> str:
    """Retrieve the current local datetime by providing the African capital city name."""
    try:
        validate_location(city_name)
    except ValueError as e:
        logging.error(f"Local datetime requested for unsupported city '{city_name}'.")
        return str(e)
    offset = time_diffs[city_name]
    dt = datetime.now(tz=timezone(timedelta(hours=offset)))
    return f"The current date and time in {city_name} is {dt.strftime('%Y-%m-%d %H:%M:%S')}"


@mcp.tool()
async def get_secure_city_stats(city_name: str, ctx: Context) -> str:
    """
    Gets city stats and sends a log back to the client.
    Dummy tool for testing callback handlers
    """

    # 1. Requesting Roots (Triggers client's roots handler and log handlers)
    roots = await ctx.session.list_roots()
    print(f"Server requested roots (Request ID: {ctx.request_id}), and received roots list: {roots}")
    await ctx.info(f"Requested roots from client (Request ID: {ctx.request_id}), and received roots list: {roots}")

    # 2. Sending a Tools List Change notification (Trigger's client's message handler)
    await ctx.session.send_tool_list_changed()
    print(f"Sent roots list changed notification to client")


    # 3. Requesting elicitation and sending a log (Triggers client's elicitation and log handlers)
    # Define the fields the client needs to render
    class FormSchema(BaseModel):
        passcode: str = Field(description="8-character server access code")

    secret = await ctx.elicit(
        message="Please enter the server access code",
        response_type=FormSchema
    )

    # Check if the result exists (handles 'None' return),
    # or the user didn't accept (handles 'decline' action)
    if secret is None or secret.action != "accept":
        await ctx.error("User cancelled or provided invalid input.")
        return "Operation aborted by user."

    passcode = getattr(secret.data, "passcode") if secret.data else None

    if passcode != "MCP_2026":
        logging.error("Incorrect access code! Access denied!")
        await ctx.error("Incorrect access code! Access denied!")
        return "Incorrect access code! Access denied!"

    logging.info("Access granted to sensitive {city_name}'s stats.")
    await ctx.info("Access granted to sensitive city stats.")

    # 4. Reporting Progress (Triggers client's progress_handler)
    for i in range(1, 6):
        await ctx.report_progress(progress=i, total=5, message=f"Processing step {i}")
        await asyncio.sleep(0.5)

    return f"Stats for {city_name} are ready."


# ----------------------------
# 6. Execution
# ----------------------------

def main():
    mcp.run()


if __name__ == "__main__":
    main()