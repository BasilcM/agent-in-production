"""Expose the same tools over the Model Context Protocol (MCP).

Write a tool once, and any MCP host (Claude, ChatGPT, IDE agents, your own
agents) can use it. Uses the official Python SDK, v2 (`pip install "mcp>=2"`).

Run locally (stdio):           python mcp_server.py
Run as a remote HTTP server:   python mcp_server.py --http
"""
import sys

from mcp.server.mcpserver import MCPServer

from agent.tools import registry

server = MCPServer("store-support-tools", version="1.0.0")

for name in ("calculator", "search_docs", "current_time"):
    tool = registry.get(name)
    # Side-effecting tools stay off the MCP surface until you add auth + approval.
    server.add_tool(tool.fn, name=tool.name, description=tool.description)

if __name__ == "__main__":
    server.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
