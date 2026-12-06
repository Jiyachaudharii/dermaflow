"""Shared plumbing for the multi-agent system.

- MCP side: `MCPToolClient` opens a stdio session to one of the DermaFlow MCP
  servers (mcp_servers/*.py), passing the agent's identity as DERMAFLOW_ACTOR.
- A2A side: `build_a2a_app` wraps a specialist agent as an A2A server
  (Agent Card at /.well-known/agent-card.json + JSON-RPC endpoint) using the
  official a2a-sdk; `A2AAgentClient` discovers an agent from its card and sends
  it a structured DataPart message.

Message contract between coordinator and specialists (A2A DataPart):
    request : {"tool": <skill id>, "args": {...}}
    response: {"agent": <name>, "tool": <skill id>, "result": {...}}

Quick lookup skills answer with a single Message. Workflow skills (the ones in an
agent's `task_skills`) run as A2A Tasks: submitted -> working -> completed/failed,
with the result returned as a data Artifact; the client also gets the task id
and final state.
"""
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers.proto_helpers import get_data_parts, new_data_artifact, new_data_message, new_task
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
                       Role, SendMessageRequest, TaskState)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette

ROOT = Path(__file__).resolve().parent.parent
MCP_SERVERS = ROOT / "mcp_servers"


# ----------------------------- MCP client -----------------------------------
class MCPToolClient:
    """Keeps one stdio MCP session open for the lifetime of an agent."""

    def __init__(self, server: str = "dataset_server.py", actor: str = "mcp-client", env: dict | None = None):
        self.server, self.actor, self.env = server, actor, env or {}
        self._session = None
        self._cm = []

    async def start(self):
        params = StdioServerParameters(
            command=sys.executable, args=[str(MCP_SERVERS / self.server)],
            env={**os.environ, "DERMAFLOW_ACTOR": self.actor, **self.env})
        cm1 = stdio_client(params)
        read, write = await cm1.__aenter__()
        cm2 = ClientSession(read, write)
        self._session = await cm2.__aenter__()
        await self._session.initialize()
        self._cm = [cm2, cm1]

    async def list_tools(self):
        return (await self._session.list_tools()).tools

    async def call(self, tool: str, args: dict) -> dict:
        res = await self._session.call_tool(tool, args)
        if res.structured_content is not None:
            out = res.structured_content
            # FastMCP wraps non-object returns as {"result": ...}
            return out
        return json.loads(res.content[0].text)

    async def close(self):
        for cm in self._cm:
            await cm.__aexit__(None, None, None)


# ----------------------------- A2A server -----------------------------------
Handler = Callable[[str, dict], Awaitable[dict]]


class ToolAgentExecutor(AgentExecutor):
    """A2A executor. Lookup skills reply with one DataPart message; workflow skills
    (task_skills) run as A2A Tasks with status updates and a data artifact."""

    def __init__(self, name: str, handler: Handler, task_skills: set[str] | None = None):
        self.name, self.handler, self.task_skills = name, handler, task_skills or set()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        parts = get_data_parts(context.message.parts) if context.message else []
        req = parts[0] if parts else {}
        tool, args = req.get("tool"), req.get("args") or {}
        if tool in self.task_skills:
            await self._run_task(context, event_queue, tool, args)
            return
        try:
            result = await self.handler(tool, args)
        except Exception as e:  # surfaced to the coordinator, not raised
            result = {"error": f"{type(e).__name__}: {e}"}
        await event_queue.enqueue_event(new_data_message(
            {"agent": self.name, "tool": tool, "result": result},
            role=Role.ROLE_AGENT, context_id=context.context_id, task_id=context.task_id))

    async def _run_task(self, context, event_queue, tool, args):
        task = context.current_task or new_task(context.task_id, context.context_id,
                                                TaskState.TASK_STATE_SUBMITTED, history=[context.message])
        await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        try:
            result = await self.handler(tool, args)
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"}
        art = new_data_artifact("result", {"agent": self.name, "tool": tool, "result": result})
        await updater.add_artifact(list(art.parts), name="result")
        if isinstance(result, dict) and result.get("error"):
            await updater.failed()
        else:
            await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError


def make_card(name: str, description: str, url: str, skills: list[dict]) -> AgentCard:
    return AgentCard(
        name=name, description=description, version="0.1.0",
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["application/json"], default_output_modes=["application/json"],
        skills=[AgentSkill(id=s["id"], name=s["id"], description=s["description"],
                           tags=s.get("tags", [])) for s in skills],
    )


def build_a2a_app(card: AgentCard, handler: Handler, on_startup=None, on_shutdown=None,
                  task_skills: set[str] | None = None) -> Starlette:
    request_handler = DefaultRequestHandler(
        agent_executor=ToolAgentExecutor(card.name, handler, task_skills),
        task_store=InMemoryTaskStore(), agent_card=card)
    routes = create_agent_card_routes(card) + create_jsonrpc_routes(request_handler, rpc_url="/")
    @contextlib.asynccontextmanager
    async def lifespan(app):
        for f in on_startup or []:
            await f()
        yield
        for f in on_shutdown or []:
            await f()

    return Starlette(routes=routes, lifespan=lifespan)


# ----------------------------- A2A client -----------------------------------
class A2AAgentClient:
    """Discovers a remote agent from its Agent Card and sends DataPart requests."""

    def __init__(self, base_url: str):
        self.base_url = base_url
        self.card = None
        self._client = None
        self._http = httpx.AsyncClient(timeout=60)

    async def connect(self):
        # A2A discovery: fetch the Agent Card, then build a client from it
        self.card = await A2ACardResolver(self._http, self.base_url).get_agent_card()
        self._client = await create_client(
            self.card, client_config=ClientConfig(streaming=False, httpx_client=self._http))
        return self

    async def send(self, tool: str, args: dict) -> dict:
        msg = new_data_message({"tool": tool, "args": args}, role=Role.ROLE_USER)
        last = None
        async for ev in self._client.send_message(SendMessageRequest(message=msg)):
            last = ev
        # StreamResponse holds either a message (lookup skills) or a task (workflow skills)
        if last is not None and last.HasField("message"):
            return get_data_parts(last.message.parts)[0]
        if last is not None and last.HasField("task"):
            t = last.task
            out = {}
            for a in t.artifacts:
                if a.name == "result":
                    out = get_data_parts(a.parts)[0]
            return {**out, "task_id": t.id, "task_state": TaskState.Name(t.status.state)}
        raise RuntimeError(f"unexpected A2A response: {last}")

    async def close(self):
        await self._client.close()
        await self._http.aclose()
