# MCP Client using FastMCP
import asyncio
import logging
from typing import Any
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult, ElicitRequestParams
from fastmcp.client.logging import LogMessage
from fastmcp.client.sampling import SamplingMessage, SamplingParams
from mcp.shared.context import RequestContext
from mcp.types import FileUrl, JSONRPCMessage, Root



# ----------------
# 1. Basic setup
# ----------------

is_transport_http = True
http_server_base_url = "http://localhost:8000/mcp"
stdio_server_script_filename = "mcp_server.py"
initialization_timeout = 30.0

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
LOGGING_LEVEL_MAP = logging.getLevelNamesMapping()

# ----------------------------
# 2. Callback handlers
# ----------------------------

async def elicitation_handler(
    message: str,
    response_type: type | None,  # noqa
    params: ElicitRequestParams,
    context: RequestContext  # noqa
) -> ElicitResult | object:
    """
    Handle server requests for user input.

    Args:
        message: The prompt to display to the user
        response_type: Python dataclass type for the response (None if no data expected)
        params: Original MCP elicitation parameters including raw JSON schema
        context: Request context with metadata

    Returns:
        - Data directly (implicitly accepts the elicitation)
        - ElicitResult for explicit control over the action
    """

    print(
        f"\n>>> Elicitation request received fron server (Request ID: {context.request_id})\n"
        f"SERVER REQUEST: {message}"
    )

    schema = params.requestedSchema or {}

    def walk_schema(sub_schema, path="") -> Any:
        """Recursively collects data based on schema structure."""
        s_type = sub_schema.get("type")
        properties = sub_schema.get("properties", {})
        required = sub_schema.get("required", [])

        # CASE 1: Nested Object
        if s_type == "object" and properties:
            container = {}
            for key, prop in properties.items():
                new_path = f"{path}.{key}" if path else key
                container[key] = walk_schema(prop, new_path)
                if container.get(key) in (None, "") and key in required:
                    raise ValueError(f"{key} is a required property")

            return container

        # CASE 2: Array (Simplified for CLI)
        elif s_type == "array":
            items_list = []
            print(f"--- Entering List for [{path}] ---")
            while True:
                item = walk_schema(sub_schema.get("items", {}), f"{path}[{len(items_list)}]")
                items_list.append(item)
                if input("Add another item to list? (y/n): ").lower() != 'y':
                    break
            return items_list

        # CASE 3: Leaf Node (Basic Data)
        else:
            description = sub_schema.get("description", path)
            enum = sub_schema.get("enum")
            suffix = f" (Options: {enum})" if enum else ""

            val = input(f"Enter {description}{suffix}: ").strip()

            if val == "":
                return None

            # Basic Type Casting with Validation
            try:
                if s_type == "integer":
                    return int(val)
                if s_type == "number":  # 'number' is the JSON Schema term for floats
                    return float(val)
            except ValueError:
                # This will be caught by the outer try-except and decline the elicitation
                raise ValueError(f"Value '{val}' is not a valid {s_type}")
            if s_type == "boolean":
                return val.lower() in ['true', '1', 't', 'y', 'yes']

            return val

    # Start recursion
    try:
        final_content = walk_schema(schema)
        return ElicitResult(action="accept", content=final_content)
    except Exception as e:
        print(f"Error during elicitation: {e}")
        return ElicitResult(action="decline")

async def log_handler(message: LogMessage) -> None:
    """Forward MCP server logs to the local (client's) Python logging system"""
    msg = message.data.get('msg')
    extra = message.data.get('extra')

    level = LOGGING_LEVEL_MAP.get(message.level.upper(), logging.INFO)
    logger.log(level, "Captured: " + msg, extra=extra)

async def notification_message_handler(message: JSONRPCMessage) -> None:
    """Handle MCP notifications from the server."""
    if hasattr(message, 'root'):
        method = message.root.method

        if method == "notifications/tools/list_changed":
            print("Tools have changed - refresh tool cache")
        elif method == "notifications/resources/list_changed":
            print("Resources have changed")
        elif method == "notifications/prompts/list_changed":
            print("Prompts have changed")

async def progress_handler(
        progress: float,
        total: float | None,
        message: str | None
) -> None:
    if total is not None and total > 0:
        percentage = (progress / total) * 100
        print(f"Progress: {percentage:.1f}% - {message or ''}")
    else:
        print(f"Progress: {progress} - {message or ''}")

async def roots_callback(context: RequestContext) -> list[Root]:
    """Handle MCP roots requests from the server."""
    print(f"Server requested roots (Request ID: {context.request_id})")
    # Dummy roots specification logic
    roots = [
        Root(uri=FileUrl("file:///path/to/root1"), name="root1"),
        Root(uri=FileUrl("file:///path/to/root2"), name="root2")
    ]
    return roots

async def sampling_handler(
        messages: list[SamplingMessage],
        params: SamplingParams,
        context:RequestContext
) -> str:
    """
    Handle server requests for LLM completions.

    Args:
        messages: Conversation messages to send to the LLM
        params: Sampling parameters (temperature, max_tokens, etc.)
        context: Request context with metadata

    Returns:
        Generated text response from your LLM
    """
    # LLM service integration should come here.
    # Current return value is a dummy
    return f"""
    Generated response for:
    - messages: {messages}
    - params: {params}
    - context: {context}
    """.strip()


# -----------------------------------------
# 3. Instantiate and Initialize MCP client
# -----------------------------------------
fastmcp_client_config: dict[str, Any] = {
    "elicitation_handler": elicitation_handler,
    "log_handler": log_handler,
    "message_handler": notification_message_handler,
    "progress_handler": progress_handler,
    "sampling_handler": sampling_handler,
    "roots": roots_callback,
    "auto_initialize": False
}

if is_transport_http:
    fastmcp_client_config["transport"] = http_server_base_url
else:
    fastmcp_client_config["transport"] = stdio_server_script_filename

client = Client(**fastmcp_client_config)
prompts, resources, tools = {}, {}, {}

async def initialize_client() -> None:
    async with client:
        # Perform preparatory operations before initializing
        print(f"Connected: {client.is_connected()}")  # Should be True
        print(f"Initialized: {client.initialize_result is not None}")  # False

        # Initialize manually with custom timeout
        result = await client.initialize(timeout=initialization_timeout)
        print(f"Server: {result.serverInfo.name}")

        _prompts = await client.list_prompts()
        for _prompt in _prompts:
            prompts[_prompt.name] = _prompt
        print(f"Server prompts: {prompts}")

        _resources = await client.list_resources()
        for _resource in _resources:
            resources[_resource.name] = _resource
        print(f"Server resources: {resources}")

        _tools = await client.list_tools()
        for _tool in _tools:
            tools[_tool.name] = _tool
        print(f"Server tools: {tools}")



# --------------
# 4. Operations
# --------------

async def call_tool(
        tool: str,
        input_args: dict[str, Any],
        mcp_client: Client = client
) -> dict[str, Any]:
    """Calls a server tool and returns a status-wrapped result."""
    if tool not in tools:
        error_message = f"Unknown tool: {tool}"
        logger.error(error_message)
        return {
            "status": "error",
            "content": error_message
        }

    async with mcp_client:
        if not mcp_client.initialize_result:
            _ = await client.initialize(timeout=initialization_timeout)

        result = await mcp_client.call_tool(tool, input_args)
        return {
            "status": "success",
            "content": result
        }

async def get_prompt(
        prompt: str,
        input_args: dict[str, Any],
        mcp_client: Client = client
) -> dict[str, Any]:
    if prompt not in prompts:
        error_message = f"Unknown prompt: {prompt}"
        logger.error(error_message)
        return {
            "status": "error",
            "content": error_message
        }

    async with mcp_client:
        if not mcp_client.initialize_result:
            _ = await client.initialize(timeout=initialization_timeout)

        result = await mcp_client.get_prompt(prompt, input_args)

        return {
            "status": "success",
            "content": result
        }

async def read_resource(
        resource: str,
        uri: str,
        mcp_client: Client = client
) -> dict[str, Any]:
    if resource not in resources:
        error_message = f"Unknown resource: {resource}"
        logger.error(error_message)
        return {
            "status": "error",
            "content": error_message
        }

    if uri != str(resources[resource].uri):
        error_message = f"Incorrect URI, {uri}, for the resource, {resource}"
        logger.error(error_message)
        return {
            "status": "error",
            "content": error_message
        }

    async with mcp_client:
        if not mcp_client.initialize_result:
            _ = await client.initialize(timeout=initialization_timeout)

        result = await mcp_client.read_resource(uri)

        return {
            "status": "success",
            "content": result
        }

# --------------
# 5. Execution
# --------------

async def main() -> None:
    await initialize_client()

    # Tool
    locale = "Praia"
    tool_name = "get_location_temperature"
    tool_response = await call_tool(
        tool=tool_name,
        input_args={"city_name":locale}
    )
    print(f"Server response for call to tool, {tool_name}:\n'{tool_response}'")

    # Resource
    resource_name = "list_supported_cities"
    resource_uri = str(resources[resource_name].uri)
    resource_response = await read_resource(
        resource=resource_name,
        uri=resource_uri
    )
    print(f"Server response for call to resource, {resource_name}:\n'{resource_response}'")

    # Prompt
    prompt_name = "create_travel_brief"
    prompt_response = await get_prompt(
        prompt=prompt_name,
        input_args={"city_name":"Ougadougou"}
    )
    print(f"Server response for call to prompt, {prompt_name}:\n'{prompt_response}'")

    # Test Callback Handlers
    result = await call_tool(
        tool="get_secure_city_stats",
        input_args={"city_name":"Abuja"}
    )
    print(f"Dummy result from callback handler test: {result}")

if __name__ == "__main__":
    asyncio.run(main())

