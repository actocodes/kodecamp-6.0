# MCP Client using LangChain
import asyncio
import logging
from typing import Any
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.callbacks import Callbacks, CallbackContext
from mcp.shared.context import RequestContext
from mcp.types import (
    CreateMessageRequestParams, CreateMessageResult, ElicitRequestParams, ElicitResult, FileUrl,
    JSONRPCMessage, LoggingMessageNotificationParams, Root, SamplingMessage, TextContent
)

# ----------------
# 1. Basic setup
# ----------------

is_transport_http = True
http_server_base_url = "http://localhost:8000/mcp"
stdio_server_script_filename = "mcp_server.py"
initialization_timeout = 30.0
server_name = "AfricanCityInfo"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
LOGGING_LEVEL_MAP = logging.getLevelNamesMapping()


# ---------------------
# 2. Callback Handlers
# ---------------------

async def elicitation_handler(
        request_context: RequestContext,  # noqa
        params: ElicitRequestParams,
        context: CallbackContext  # noqa
) -> ElicitResult:
    """
    Handle server requests for user input.

    Args:
        request_context: Request state with metadata
        params: Original MCP elicitation parameters including raw JSON schema
        context: Callback context with metadata

    Returns:
        - Data directly (implicitly accepts the elicitation)
        - ElicitResult for explicit control over the action
    """
    print(f"\n>>> SERVER REQUEST: {params.message}")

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


async def log_handler(
        params: LoggingMessageNotificationParams,
        context: CallbackContext,
) -> None:
    """Handle log messages from MCP servers."""
    level = LOGGING_LEVEL_MAP.get(params.level.upper(), logging.INFO)
    logger.log(level, "Captured: " + f"[{context.server_name}] {params.data}")


async def progress_handler(
        progress: float,
        total: float | None,
        message: str | None,
        context: CallbackContext,
) -> None:
    """Handle progress updates from MCP servers."""
    tool_info = f" ({context.tool_name})" if context.tool_name else ""

    if total is not None and total > 0:
        percentage = (progress / total) * 100
        print(f"[{context.server_name}{tool_info}] Progress: {percentage:.1f}% - {message}")
    else:
        print(f"[{context.server_name}{tool_info}] Progress: {progress} - {message or ''}")


# -------------------------------------------------
# 3. Protocol Integration/Synchronization Handlers
# -------------------------------------------------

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


async def roots_update_handler(
        mcp_client: MultiServerMCPClient,
        _server_name: str,
        new_root_paths: list[dict[str, FileUrl]]
) -> None:
    """
    Dynamically updates the roots for a specific server.

    Args:
        mcp_client: The MultiServerMCPClient instance.
        _server_name: The key of the server in the client's registry.
        new_root_paths: A list of dicts with 'uri' and 'name' (e.g., [{"uri": "file:///...", "name": "docs"}])
    """

    # Access the underlying session for the specific server
    session = mcp_client.session(_server_name)

    if not session:
        print(f"Error: Server '{_server_name}' not found.")
        return

    # Convert raw roots data into MCP Root objects
    updated_roots = [
        Root(uri=r['uri'], name=r.get('name'))
        for r in new_root_paths
    ]

    # Update the session state
    # This ensures that when the server sends a 'roots/list' request,
    # the session automatically replies with this new list.
    session.roots = updated_roots

    print(f"Successfully updated roots for {server_name}.")


async def sampling_handler(
        messages: list[SamplingMessage],
        params: CreateMessageRequestParams,
        context: RequestContext | None = None
) -> CreateMessageResult:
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
    response_message = f"""
        Generated response for:
        - messages: {messages}
        - params: {params}
        - context: {context}
        """.strip()

    return CreateMessageResult(
        role="assistant",
        content=TextContent(type="text", text=response_message),
        model="model_name"  # Report back which model was actually used
    )


# -----------------------------------------
# 4. Instantiate and Initialize MCP client
# -----------------------------------------

langchain_mcp_client_config: dict[str, Any] = {
    server_name: {
        "transport": "http",
        "url": http_server_base_url,
        "headers": {
            "X-Custom-Header": "custom-header-value"
        }
    }
}

callback_handlers_mapping: dict[str, Any] = {
    "on_elicitation": elicitation_handler,
    "on_logging_message": log_handler,
    "on_progress": progress_handler
}

if is_transport_http:
    langchain_mcp_client_config[server_name]["transport"] = "http"
else:
    langchain_mcp_client_config[server_name]["transport"] = "stdio"

client = MultiServerMCPClient(
    langchain_mcp_client_config,
    callbacks=Callbacks(**callback_handlers_mapping)
)

prompts, resources, tools = {}, {}, {}


async def initialize_client() -> None:
    # Perform preparatory operations
    print(f"Connections: {client.connections}")

    _resources = await client.get_resources()
    for _resource in _resources:
        resources[_resource.metadata["uri"]] = (_resource, _resource.as_string() , _resource.model_dump_json())
    print(f"Server resources: {resources}")

    _tools = await client.get_tools()
    for _tool in _tools:
        tools[_tool.name] = _tool
    print(f"Server tools: {tools}")


# --------------
# 4. Operations
# --------------

async def call_tool(
        tool_name: str,
        input_args: dict[str, Any],
        mcp_client: MultiServerMCPClient = client  # noqa
) -> dict[str, Any]:
    """Calls a server tool and returns a status-wrapped result."""
    if tool_name not in tools:
        error_message = f"Unknown tool: {tool_name}"
        logger.error(error_message)
        return {
            "status": "error",
            "content": error_message
        }

    tool = tools[tool_name]
    try:
        result = await tool.ainvoke(input_args)
        return {
            "status": "success",
            "content": result
        }
    except Exception as e:
        logger.error(e)
        return {
            "status": "error2",
            "content": str(e)
        }


async def get_prompt(
        prompt_name: str,
        input_args: dict[str, Any],
        mcp_client: MultiServerMCPClient = client
) -> dict[str, Any]:

    try:
        result = await mcp_client.get_prompt(
            server_name=server_name,
            prompt_name=prompt_name,
            arguments=input_args
        )
        return {
            "status": "success",
            "content": result
        }
    except Exception as e:
        return {
            "status": "error",
            "content": str(e)
        }


# --------------
# 5. Execution
# --------------

async def main() -> None:
    await initialize_client()

    # Tool
    locale = "Gaborone"
    tool_name = "get_location_temperature"
    tool_response = await call_tool(
        tool_name=tool_name,
        input_args={"city_name": locale}
    )
    print(f"Server response for call to tool, {tool_name}:\n'{tool_response}'")

    # Prompt
    prompt_name = "create_travel_brief"
    prompt_response = await get_prompt(
        prompt_name=prompt_name,
        input_args={"city_name": "Ouagadougou"}
    )
    print(f"Server response for call to prompt, {prompt_name}:\n'{prompt_response}'")

if __name__ == "__main__":
    asyncio.run(main())
