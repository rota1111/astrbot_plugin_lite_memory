"""Scoped bridge for AstrBot 4.29 ContextManager (no public compact event).

One reversible wrapper; ContextVar associates the actual runner task with its
message event. Calls from summary providers/other plugins have no event binding.
Only a changed context queues durable raw messages. No model calls in this path.
"""

import functools
import json
import weakref
from contextvars import ContextVar

active_event = ContextVar("lite_memory_compression_event", default=None)
listeners = {}
runners = weakref.WeakValueDictionary()


def bind(event, runner):
    active_event.set((event, runner))
    if runner is not None and hasattr(runner, "context"):
        try:
            runners[id(runner)] = runner
        except TypeError:
            pass


def unbind(runner):
    runners.pop(id(runner), None)
    active_event.set(None)


original = None
wrapper = None


def signature(messages):
    return json.dumps(
        [m.model_dump() if hasattr(m, "model_dump") else m for m in messages],
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def install(owner, callback, boundary):
    global original, wrapper
    from astrbot.core.agent.context.manager import ContextManager

    listeners[owner] = (callback, boundary)
    if wrapper is not None:
        return
    original = ContextManager.process
    base = original

    @functools.wraps(original)
    async def process(manager, messages, *args, **kwargs):
        binding = active_event.get()
        hooks = []
        event = None
        if binding is not None:
            event, run_context = binding
            # A failed runner may never emit on_agent_done. Its stale binding
            # cannot claim a different manager/input list later in the task.
            if (
                run_context is not None
                and getattr(run_context, "messages", None) is not messages
            ):
                event = None
        if event is None:
            for runner in list(runners.values()):
                if getattr(runner, "messages", None) is messages:
                    event = getattr(runner.context, "event", None)
                    break
        if event is not None:
            for callback, get_boundary in list(listeners.values()):
                try:
                    hooks.append((callback, await get_boundary(event)))
                except Exception:
                    from astrbot.api import logger

                    logger.exception("[LiteMemory] 压缩前原话边界保存失败")
        before = signature(messages) if hooks else None
        if hooks:
            from . import deferred

            result = await deferred.process(
                base, manager, messages, event, args, kwargs
            )
        else:
            result = await base(manager, messages, *args, **kwargs)
        if hooks and before != signature(result):
            for callback, mark in hooks:
                try:
                    await callback(event, mark)
                except Exception:
                    from astrbot.api import logger

                    logger.exception(
                        "[LiteMemory] 压缩整理入队失败；原话仍保留，可手动整理"
                    )
        return result

    wrapper = process
    ContextManager.process = wrapper


def uninstall(owner):
    global original, wrapper
    from astrbot.core.agent.context.manager import ContextManager

    listeners.pop(owner, None)
    if not listeners and wrapper is not None:
        from . import deferred

        runners.clear()
        deferred.cancel_all()
        if ContextManager.process is wrapper:
            ContextManager.process = original
        # If another plugin wrapped ours, keep the chain intact. Listener set is empty.
        else:
            return
        original = wrapper = None
