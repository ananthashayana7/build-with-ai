"""The shipping team's MCP server: their tracking tools, for any agent that speaks MCP.

python shipping_server.py   (an agent usually starts it for you)
"""
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("shipping", log_level="WARNING")

PACKAGES = {"1042": ("Out for delivery", "Bengaluru hub", "today by 7 PM"),
            "1043": ("Packed", "Pune warehouse", "Thursday")}


@server.tool()
def track_package(order_id: str) -> str:
    """Track where an order's package is right now.

    Args:
        order_id: The order number, 4 digits, like 1042
    """
    if order_id not in PACKAGES:
        # a crash would reach the model as a vague error, so say what went wrong
        raise ToolError(f"no package for order {order_id!r}. Order IDs are 4 digits, like 1042.")
    status, place, eta = PACKAGES[order_id]
    return f"{status}. At: {place}. Arrives: {eta}."


@server.tool()
def delivery_slots(city: str) -> str:
    """List the delivery time slots for a city.

    Args:
        city: A city name, like Bengaluru
    """
    if city.strip().lower() != "bengaluru":
        return f"We don't deliver to {city} yet."
    return "Morning 9 to 12, Afternoon 12 to 4, Evening 4 to 8"


if __name__ == "__main__":
    server.run()        # talks MCP over stdin and stdout
