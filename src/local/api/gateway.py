"""FastAPI gateway for LoCAL2.

Endpoints:
  WS   /ws/chat/{session_id}          — streaming query/response
  WS   /ws/bus/{session_id}           — raw bus event stream (dev mode)
  GET  /api/sessions                  — list sessions
  GET  /api/sessions/{id}             — session message history
  DELETE /api/sessions/{id}           — delete session
  POST /api/sessions/{id}/compact     — trigger context compaction
  GET  /api/settings/{section}        — read a config YAML section
  PUT  /api/settings/{section}        — write a config YAML section
  GET  /api/models                    — list Ollama models
  POST /api/feedback                  — submit thumbs up/down
  GET  /health                        — liveness check
  GET  /                              — serves frontend/dist/index.html

Call configure(conversation_service=...) before starting uvicorn to inject
the shared ConversationService instance.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from local.api.settings_api import list_sections, read_section, write_section
from local.api.ws_bridge import CHAT_NOTIFICATIONS, translate, translate_for_session
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import CompactionRequest, ConfigReload, UserFeedback
from local.protocol.subjects import TRANSPORT_PROBE
from local.session.local_session import LoCALSession
from local.config_loader import get_config
from local.services.conversation_service import ConversationService
from local.transport.bus_config import PROXY_BACKEND_ADDR, PROXY_FRONTEND_ADDR
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

logger = logging.getLogger(__name__)

_NOTIFICATION_PROBE_TIMEOUT_SECONDS = 3.0
_NOTIFICATION_PROBE_INTERVAL_MS = 100


def _wait_for_notification_subscription(subscriber, publisher, session_id: str, stop_event) -> bool:
    """Wait until the notification SUB subscription has propagated through the proxy."""
    probe_id = uuid.uuid4().hex
    probe = MessageEnvelope.create(
        message_type="transport_probe",
        subject=TRANSPORT_PROBE,
        sender_id="ws-notification-listener",
        payload={"session_id": session_id},
        correlation_id=probe_id,
        metadata={"session_id": session_id},
    )
    deadline = time.monotonic() + _NOTIFICATION_PROBE_TIMEOUT_SECONDS
    while not stop_event.is_set() and time.monotonic() < deadline:
        publisher.publish(probe)
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        reply = subscriber.receive_with_timeout(
            min(_NOTIFICATION_PROBE_INTERVAL_MS, remaining_ms)
        )
        if (
            reply is not None
            and reply.subject == TRANSPORT_PROBE
            and reply.correlation_id == probe_id
        ):
            return True
    return False


def _positive_float(value, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if parsed > 0 and math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _session_timeout_for(generator_cfg: dict, search_cfg: dict) -> float:
    max_tool_iterations = max(
        1, int(_positive_float(generator_cfg.get("max_tool_iterations", 5), 5.0))
    )
    max_tool_calls = max(
        1, int(_positive_float(generator_cfg.get("max_tool_calls_per_query", 10), 10.0))
    )
    tool_timeout = _positive_float(generator_cfg.get("tool_timeout", 40), 40.0)
    if search_cfg.get("provider", "noapi_google") in ("noapi_google", "google", "google_browser"):
        tool_timeout = max(
            tool_timeout,
            _positive_float(search_cfg.get("timeout", 30), 30.0)
            + _positive_float(search_cfg.get("manual_captcha_timeout", 300), 300.0)
            + 30.0,
        )
    ollama_timeout = _positive_float(generator_cfg.get("ollama_timeout", 120), 120.0)
    return max(
        180.0,
        max_tool_iterations * ollama_timeout + max_tool_calls * tool_timeout + 60.0,
    )



# Package data location (populated by 'make dist'); dev fallback is frontend/dist/.
_PACKAGE_STATIC = Path(__file__).resolve().parent / "static"
_DEV_DIST = Path(__file__).resolve().parent.parent.parent.parent / "frontend" / "dist"
_FRONTEND_DIST = _PACKAGE_STATIC if (_PACKAGE_STATIC / "index.html").exists() else _DEV_DIST

# Injected by configure() before uvicorn starts.
_conversation_service: ConversationService | None = None
_memory_service = None

_WEB_TOOLS      = {"web_search", "web_fetch"}
_GROUNDED_TOOLS = {"search_memory", "search_library", "search_papers"}


def _derive_groundedness(tool_names: set) -> str:
    if tool_names & _WEB_TOOLS:
        return "web"
    if tool_names & _GROUNDED_TOOLS:
        return "grounded"
    return "knowledge"


def configure(*, conversation_service: ConversationService, memory_service=None) -> None:
    """Inject shared services before the server starts."""
    global _conversation_service, _memory_service
    _conversation_service = conversation_service
    _memory_service = memory_service


def _get_conv() -> ConversationService:
    if _conversation_service is None:
        raise HTTPException(status_code=503, detail="ConversationService not configured")
    return _conversation_service


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.publisher = ZmqPublisher(PROXY_FRONTEND_ADDR, bind=False)
    yield
    app.state.publisher.close()


app = FastAPI(title="LoCAL2 API", lifespan=_lifespan)

# Mount static assets if the frontend has been built.
if _FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_DIST / "assets")), name="assets")


# ---------------------------------------------------------------------------
# WebSocket — chat stream
# ---------------------------------------------------------------------------

@app.websocket("/ws/chat/{session_id}")
async def ws_chat(websocket: WebSocket, session_id: str) -> None:
    """Stream a query/response conversation turn over WebSocket.

    Client sends: ``{"query": "...", "attachments": [...]}``
    Server streams typed events until the response (+ critique trail) arrive.

    A background notification task runs for the full connection lifetime so that
    async events (e.g. library.ingest.complete) reach the browser even when no
    query turn is in progress.
    """
    await websocket.accept()
    publisher: ZmqPublisher = websocket.app.state.publisher
    loop = asyncio.get_event_loop()

    # -- Background async notifications (not tied to any query turn) ----------
    _ASYNC_SUBJECTS = CHAT_NOTIFICATIONS
    notif_queue: asyncio.Queue = asyncio.Queue()
    stop_notif = threading.Event()

    def _notif_listener() -> None:
        sub = ZmqSubscriber(
            PROXY_BACKEND_ADDR,
            subscriptions=[*_ASYNC_SUBJECTS, TRANSPORT_PROBE],
            bind=False,
        )
        try:
            while not stop_notif.is_set():
                if _wait_for_notification_subscription(sub, publisher, session_id, stop_notif):
                    break
                if not stop_notif.is_set():
                    logger.warning(
                        "ws_chat: notification subscription not ready for session %s; retrying",
                        session_id,
                    )
            while not stop_notif.is_set():
                env = sub.receive_with_timeout(300)
                if env is not None and env.subject != TRANSPORT_PROBE:
                    asyncio.run_coroutine_threadsafe(notif_queue.put(env), loop)
        finally:
            sub.close()

    async def _notif_forwarder() -> None:
        while True:
            env = await notif_queue.get()
            msg = translate_for_session(env, session_id)
            if msg is not None:
                try:
                    await websocket.send_json(msg)
                except Exception:
                    return

    threading.Thread(target=_notif_listener, daemon=True, name="ws-notif-listener").start()
    notif_task = asyncio.create_task(_notif_forwarder())
    active_stream_cancel: threading.Event | None = None

    try:
        while True:
            # Wait for the next query on this connection.
            data = await websocket.receive_json()
            query: str = data.get("query", "").strip()
            if not query:
                continue
            attachments: list = data.get("attachments") or []
            user_id: str = data.get("user_id", "default")
            native: bool = bool(data.get("native", False))
            query_id = data.get("query_id")
            if not isinstance(query_id, str) or not query_id.strip():
                query_id = None

            logger.debug("ws_chat: query received session_id=%s user_id=%s native=%s query=%r", session_id, user_id, native, query[:60])
            session = LoCALSession(publisher, session_id=session_id, user_id=user_id)
            queue: asyncio.Queue = asyncio.Queue()
            stream_cancel = threading.Event()
            active_stream_cancel = stream_cancel

            def _stream() -> None:
                try:
                    generator_cfg = get_config("generator") or {}
                    search_cfg = get_config("web_search") or {}
                    session_timeout = _session_timeout_for(generator_cfg, search_cfg)
                    for env in session.stream(
                        query, query_id=query_id, attachments=attachments or None, native=native,
                        timeout=max(180.0, session_timeout), cancel_event=stream_cancel,
                    ):
                        if stream_cancel.is_set():
                            break
                        asyncio.run_coroutine_threadsafe(queue.put(env), loop)
                finally:
                    if not stream_cancel.is_set():
                        asyncio.run_coroutine_threadsafe(queue.put(None), loop)

            loop.run_in_executor(None, _stream)

            while True:
                env = await queue.get()
                if env is None:
                    break
                msg = translate(env)
                if msg is not None:
                    await websocket.send_json(msg)
    except WebSocketDisconnect:
        pass
    finally:
        if active_stream_cancel is not None:
            active_stream_cancel.set()
        stop_notif.set()
        notif_task.cancel()


# ---------------------------------------------------------------------------
# WebSocket — raw bus stream (developer mode)
# ---------------------------------------------------------------------------

@app.websocket("/ws/bus/{session_id}")
async def ws_bus(websocket: WebSocket, session_id: str) -> None:
    """Stream every bus envelope as JSON for developer mode.

    Subscribes to all subjects (ZMQ empty-string prefix matches everything).
    No correlation_id filtering — all traffic is forwarded.
    """
    await websocket.accept()
    logger.debug("ws_bus: session %s connected", session_id)
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def _subscribe() -> None:
        sub = ZmqSubscriber(PROXY_BACKEND_ADDR, subscriptions=[""], bind=False)
        try:
            while not stop.is_set():
                msg = sub.receive_with_timeout(200)
                if msg is not None:
                    asyncio.run_coroutine_threadsafe(queue.put(msg), loop)
        finally:
            sub.close()

    loop.run_in_executor(None, _subscribe)

    try:
        while True:
            env: MessageEnvelope = await queue.get()
            await websocket.send_json({
                "subject": env.subject,
                "sender_id": env.sender_id,
                "correlation_id": env.correlation_id,
                "payload": env.payload,
            })
    except WebSocketDisconnect:
        pass
    finally:
        stop.set()


# ---------------------------------------------------------------------------
# Sessions REST API
# ---------------------------------------------------------------------------

@app.get("/api/sessions")
async def list_sessions_endpoint(user_id: Optional[str] = None) -> JSONResponse:
    return JSONResponse(_get_conv().list_sessions(user_id=user_id))


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> JSONResponse:
    conv = _get_conv()
    if not conv.has_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    history = conv.get_transcript(session_id) if hasattr(conv, "get_transcript") else conv.get_history(session_id)

    engrams = _memory_service.get_session_engrams(session_id) if _memory_service else []
    engrams_by_query_id = {
        str(engram.get("metadata", {}).get("query_id") or engram.get("id")): engram
        for engram in engrams
    }
    pending_query_id = None
    enriched: list[dict] = []
    i = 0
    while i < len(history):
        msg = history[i]
        role = msg.get("role", "")
        if role == "user":
            pending_query_id = msg.get("query_id")
            enriched.append({"role": "user", "content": msg.get("content") or "", "query_id": pending_query_id})
            i += 1
        elif role == "assistant":
            # Accumulate tool names, args, and results across this exchange.
            tool_names: set[str] = set()
            tool_calls_out: list[dict] = []
            final_content = (msg.get("content") or "").strip()
            turn_model = msg.get("model")
            turn_prompt_tokens = msg.get("prompt_tokens")

            def _collect_calls(m: dict) -> list[dict]:
                calls = []
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    if name:
                        tool_names.add(name)
                        raw_args = fn.get("arguments", {})
                        args = raw_args if isinstance(raw_args, dict) else {}
                        calls.append({"tool": name, "args": args, "result": "", "sources": []})
                return calls

            pending_calls = _collect_calls(msg)
            j = i + 1
            while j < len(history) and history[j].get("role") in ("tool", "assistant"):
                h = history[j]
                if h.get("role") == "tool":
                    result = (h.get("content") or "").strip()
                    if pending_calls:
                        call = pending_calls.pop(0)
                        call["result"] = result
                        call["sources"] = h.get("sources") or []
                        tool_calls_out.append(call)
                elif h.get("role") == "assistant":
                    c = (h.get("content") or "").strip()
                    if c:
                        final_content = c
                        turn_model = h.get("model") or turn_model
                        turn_prompt_tokens = h.get("prompt_tokens") or turn_prompt_tokens
                    pending_calls.extend(_collect_calls(h))
                j += 1

            # Preserve calls that have no tool result yet (for example when the
            # history ends or the next user turn arrives after an interrupted run).
            tool_calls_out.extend(pending_calls)

            score, feedback, thinking, engram_id, rubric_name, rubric_text = None, "", "", None, "", ""
            engram = engrams_by_query_id.get(str(pending_query_id)) if pending_query_id else None
            if engram:
                
                meta = engram.get("metadata") or {}
                score = meta.get("critic_score")
                feedback = meta.get("critic_feedback") or ""
                thinking = meta.get("thinking") or ""
                rubric_name = meta.get("critic_rubric") or ""
                rubric_text = meta.get("critic_rubric_text") or ""
                engram_id = engram.get("id")
            turn_query_id = pending_query_id
            pending_query_id = None
            sources_out = [
                source
                for call in tool_calls_out
                for source in (call.get("sources") or [])
            ]
            enriched.append({
                "role": "assistant",
                "content": final_content,
                "query_id": turn_query_id,
                "model": turn_model,
                "prompt_tokens": turn_prompt_tokens,
                "groundedness": _derive_groundedness(tool_names),
                "critic_score": score,
                "critic_feedback": feedback,
                "critic_rubric_name": rubric_name,
                "critic_rubric_text": rubric_text,
                "thinking": thinking,
                "tool_calls": tool_calls_out if tool_calls_out else None,
                "sources": sources_out or None,
                "engram_id": engram_id,
            })
            i = j
        else:
            i += 1

    context_log = _get_conv().get_context_log(session_id)
    return JSONResponse({"session_id": session_id, "messages": enriched, "context_log": context_log, "token_count": conv.get_token_count(session_id)})


@app.delete("/api/memory/{engram_id}")
async def delete_engram(engram_id: str) -> JSONResponse:
    if not _memory_service:
        raise HTTPException(status_code=503, detail="Memory service unavailable")
    _memory_service.delete_episodic(engram_id)
    return JSONResponse({"deleted": engram_id})


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> JSONResponse:
    _get_conv().delete_session(session_id)
    return JSONResponse({"deleted": session_id})


@app.post("/api/sessions/{session_id}/compact")
async def compact_session(session_id: str) -> JSONResponse:
    publisher: ZmqPublisher = app.state.publisher
    publisher.publish(CompactionRequest(session_id=session_id), sender_id="gateway", session_id=session_id)
    return JSONResponse({"status": "compaction_requested", "session_id": session_id})


# ---------------------------------------------------------------------------
# Settings REST API
# ---------------------------------------------------------------------------

@app.get("/api/settings")
async def get_all_settings() -> JSONResponse:
    result: dict[str, Any] = {}
    for section in list_sections():
        try:
            result[section] = read_section(section)
        except Exception as exc:
            logger.warning("settings: could not read section %r: %s", section, exc)
            result[section] = {}
    return JSONResponse(result)


@app.get("/api/settings/{section}")
async def get_settings_section(section: str) -> JSONResponse:
    try:
        return JSONResponse(read_section(section))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.put("/api/settings/{section}")
async def put_settings_section(section: str, body: dict) -> JSONResponse:
    try:
        write_section(section, body)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    # Notify participants to hot-reload their config.
    publisher: ZmqPublisher = app.state.publisher
    publisher.publish(ConfigReload(target=section), sender_id="gateway")
    return JSONResponse({"saved": section})


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@app.get("/api/models")
async def list_models() -> JSONResponse:
    """Return names of locally available Ollama models."""
    try:
        import ollama
        resp = ollama.list()
        names = sorted(m.model for m in resp.models if m.model)
        return JSONResponse({"models": names})
    except Exception as exc:
        logger.warning("list_models: ollama.list() failed: %s", exc)
        return JSONResponse({"models": []})


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

class FeedbackRequest(BaseModel):
    query_id: str
    session_id: Optional[str] = None
    sentiment: str  # "positive" | "negative"


@app.post("/api/feedback")
async def post_feedback(body: FeedbackRequest) -> JSONResponse:
    if body.sentiment not in ("positive", "negative"):
        raise HTTPException(status_code=422, detail="sentiment must be 'positive' or 'negative'")
    publisher: ZmqPublisher = app.state.publisher
    publisher.publish(
        UserFeedback(query_id=body.query_id, session_id=body.session_id or "", sentiment=body.sentiment),
        sender_id="gateway",
        correlation_id=body.query_id,
        session_id=body.session_id or "",
    )
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Attachment upload
# ---------------------------------------------------------------------------

@app.post("/api/attachments")
async def upload_attachment(file: UploadFile) -> JSONResponse:
    """Process an uploaded file and return an attachment dict for the chat payload.

    Saves the raw file to ``~/.local2/uploads/<filename>`` so that
    LibraryAgentTool can locate it by name for ingestion.

    Returns ``{type, name, data}`` where type is ``"text"`` or ``"image"``,
    or ``{type: "error", name, error}`` for unsupported/failed files.
    """
    import re
    from local.data_dir import get_data_dir
    from local.utils.file_extract import process_for_attachment

    raw_name = file.filename or "upload"
    filename = re.split(r"[/\\:]", raw_name)[-1] or "upload"
    raw = await file.read()

    uploads_dir = get_data_dir() / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    upload_path = uploads_dir / filename
    upload_path.write_bytes(raw)

    try:
        result = process_for_attachment(str(upload_path))
        result["name"] = filename
    except Exception:
        result = {"type": "error", "name": filename, "error": "extraction failed"}

    return JSONResponse(result)


# ---------------------------------------------------------------------------
# Health + SPA fallback
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str = "") -> FileResponse:  # path captured for routing; not used directly
    """Serve index.html for all non-API, non-asset paths (React client routing)."""
    index = _FRONTEND_DIST / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend not built. Run: cd frontend && npm run build")
    return FileResponse(str(index))
