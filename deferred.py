"""Prepare native summaries off the request path and rebase only matching history."""

import asyncio
import copy
import hashlib
import time
from contextvars import ContextVar
from dataclasses import dataclass

from astrbot.api import logger
from astrbot.core.agent.context.compressor import (
    LLMSummaryCompressor,
    TruncateByTurnsCompressor,
)

internal = ContextVar("lite_summary", default=False)
jobs = {}


@dataclass
class Job:
    task: asyncio.Task
    started: float


def fingerprint(messages):
    from .compression import signature

    return hashlib.sha256(signature(messages).encode()).digest()


async def prepare(compressor, history):
    token = internal.set(True)
    try:
        result = await asyncio.wait_for(compressor(history), timeout=100)
        if (
            result is history
            or len(result) < 2
            or not str(result[0].content).startswith(
                "Our previous history conversation summary:"
            )
        ):
            return None
        cut = len(history) - len(result) + 2
        if cut <= 0 or fingerprint(history[cut:]) != fingerprint(result[2:]):
            return None
        return cut, fingerprint(history[:cut]), result[:2]
    except Exception as exc:
        logger.warning("[LiteMemory] Background summary failed: %s", type(exc).__name__)
        return None
    finally:
        internal.reset(token)


def cancel_all():
    for job in jobs.values():
        job.task.cancel()
    jobs.clear()


async def process(base, manager, messages, event, args, kwargs):
    compressor = manager.compressor
    cfg = manager.config
    if (
        not isinstance(compressor, LLMSummaryCompressor)
        or cfg.max_context_tokens <= 0
        or cfg.enforce_max_turns != -1
    ):
        return await base(manager, messages, *args, **kwargs)
    start = next(
        (i for i, m in enumerate(messages) if m.role != "system"), len(messages)
    )
    history = messages[start:]
    key = (
        str(event.unified_msg_origin),
        getattr(event, "get_extra", lambda _: None)("conversation_id") or "",
    )
    now = time.monotonic()
    for k, j in list(jobs.items()):
        if now - j.started > 3600:
            j.task.cancel()
            jobs.pop(k)
    job = jobs.get(key)
    trusted = kwargs.get("trusted_token_usage", args[0] if args else 0)
    if job and job.task.done():
        ready = None if job.task.cancelled() else job.task.result()
        if ready:
            jobs.pop(key, None)
            cut, digest, pair = ready
            if cut < len(history) and fingerprint(history[:cut]) == digest:
                messages = messages[:start] + pair + history[cut:]
                history = messages[start:]
                manager.revision += 1
                trusted = 0
                logger.info("[LiteMemory] Applied background context summary")
            job = None
        elif now - job.started > 300:
            jobs.pop(key, None)
            job = None
    total = manager.token_counter.count_tokens(messages, trusted)
    maximum = cfg.max_context_tokens
    if total >= maximum * 0.92:
        if job:
            job.task.cancel()
            jobs.pop(key, None)
        # Avoid a remote call near the hard ceiling. Use the host's round-safe fallback.
        local = copy.copy(manager)
        local.compressor = TruncateByTurnsCompressor(truncate_turns=cfg.truncate_turns)
        result = await base(local, messages, trusted_token_usage=trusted)
        manager.revision = local.revision
        return result
    if (
        total >= maximum * 0.70
        and not job
        and len(jobs) < 16
        and sum(m.role == "user" for m in history) > 1
    ):
        worker = copy.copy(compressor)
        worker.request_event_emitter = None
        worker.keep_recent_ratio = max(0.01, worker.keep_recent_ratio)
        logger.info("[LiteMemory] Preparing context summary in background")
        task = asyncio.create_task(
            prepare(worker, copy.deepcopy(history)), name="lite-background-summary"
        )
        jobs[key] = Job(task, now)
    return messages
