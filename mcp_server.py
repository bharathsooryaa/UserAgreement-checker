import asyncio
import json
from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

from agent.tools import tos_ingest, tos_query, tos_flag, tos_score, tos_diff, tos_report

server = Server("tos-guardian")

@server.list_tools()
async def list_tools():
    """List available tools for Model Context Protocol clients."""
    return [
        types.Tool(
            name="tos_ingest",
            description="Ingest a Terms of Service agreement from a URL or PDF path into the database.",
            inputSchema={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Web URL or local path to a PDF file."},
                    "title":  {"type": "string", "description": "Optional human-readable document name."}
                },
                "required": ["source"]
            }
        ),
        types.Tool(
            name="tos_query",
            description="Ask a plain English question about an ingested Terms of Service document.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id":   {"type": "string", "description": "Unique document identifier."},
                    "question": {"type": "string", "description": "Plain English question."}
                },
                "required": ["doc_id", "question"]
            }
        ),
        types.Tool(
            name="tos_flag",
            description="Autonomously scan an ingested Terms of Service and flag predatory terms.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Unique document identifier."}
                },
                "required": ["doc_id"]
            }
        ),
        types.Tool(
            name="tos_score",
            description="Calculate and return a graded risk scorecard for a document.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Unique document identifier."}
                },
                "required": ["doc_id"]
            }
        ),
        types.Tool(
            name="tos_diff",
            description="Semantically compare two ingested versions of a document.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id_v1": {"type": "string", "description": "ID of older document version."},
                    "doc_id_v2": {"type": "string", "description": "ID of newer document version."}
                },
                "required": ["doc_id_v1", "doc_id_v2"]
            }
        ),
        types.Tool(
            name="tos_report",
            description="Generate a complete legal audit report in markdown format.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Unique document identifier."}
                },
                "required": ["doc_id"]
            }
        ),
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    """Dispatch tool execution calls from Model Context Protocol clients."""
    try:
        if name == "tos_ingest":
            source = arguments.get("source")
            title = arguments.get("title")
            res = tos_ingest(source, title)
            return [types.TextContent(type="text", text=res)]
            
        elif name == "tos_query":
            doc_id = arguments.get("doc_id")
            question = arguments.get("question")
            res = tos_query(doc_id, question)
            return [types.TextContent(type="text", text=res)]
            
        elif name == "tos_flag":
            doc_id = arguments.get("doc_id")
            res = tos_flag(doc_id)
            return [types.TextContent(type="text", text=res)]
            
        elif name == "tos_score":
            doc_id = arguments.get("doc_id")
            res = tos_score(doc_id)
            return [types.TextContent(type="text", text=res)]
            
        elif name == "tos_diff":
            doc_id_v1 = arguments.get("doc_id_v1")
            doc_id_v2 = arguments.get("doc_id_v2")
            res = tos_diff(doc_id_v1, doc_id_v2)
            return [types.TextContent(type="text", text=res)]
            
        elif name == "tos_report":
            doc_id = arguments.get("doc_id")
            res = tos_report(doc_id)
            return [types.TextContent(type="text", text=res)]
            
        else:
            raise ValueError(f"Unknown tool: {name}")
            
    except Exception as e:
        return [types.TextContent(type="text", text=json.dumps({"status": "error", "message": str(e)}))]

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    asyncio.run(main())
