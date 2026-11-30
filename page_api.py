"""Read-only, authenticated dashboard extension. No extra port or model calls."""

import asyncio

from fastapi.responses import JSONResponse

from astrbot.api.web import request

from .semantic import namespace

PREFIX = "/astrbot_plugin_lite_memory/manage"


class PageAPI:
    def __init__(self, plugin):
        self.plugin = plugin

    def register(self):
        for name, handler in [
            ("status", self.status),
            ("records", self.records),
            ("detail", self.detail),
        ]:
            self.plugin.context.register_web_api(
                PREFIX + "/" + name, handler, ["GET"], "轻量记忆插件：" + name
            )

    def guard(self):
        # Host authenticates /api/plug/*; enforce the bound identity too, fail closed.
        if not request.username:
            return JSONResponse(
                {"status": "error", "message": "请先登录 AstrBot 后台"}, status_code=401
            )
        if self.plugin.stopped:
            return JSONResponse(
                {"status": "error", "message": "插件已停止，请刷新页面"},
                status_code=503,
            )
        return None

    @staticmethod
    def error(message):
        return JSONResponse({"status": "error", "message": message}, status_code=400)

    @staticmethod
    def ok(data):
        return JSONResponse(
            {"status": "ok", "data": data}, headers={"Cache-Control": "no-store"}
        )

    async def status(self):
        guard = self.guard()
        if guard is not None:
            return guard
        provider = self.plugin._embedding_provider()
        space = namespace(provider) if provider else None
        data = await asyncio.to_thread(self.plugin.store.panel_status, space)
        data.update(
            {
                "name": "轻量记忆插件",
                "compression_bridge": self.plugin.bridge_installed,
                "embedding_provider_id": self.plugin.config.get(
                    "embedding_provider_id", ""
                ),
                "last_background_error": self.plugin.last_background_error,
                "policy": self.plugin.store.policy,
            }
        )
        return self.ok(data)

    async def records(self):
        guard = self.guard()
        if guard is not None:
            return guard
        try:
            args = request.query
            data = await asyncio.to_thread(
                self.plugin.store.panel_records,
                args.get("layer", "short"),
                args.get("q", ""),
                args.get("state", ""),
                args.get("subject", ""),
                int(args.get("page", "1")),
                int(args.get("size", "20")),
            )
            return self.ok(data)
        except (ValueError, TypeError):
            return self.error("筛选条件无效，请检查层级、状态和页码")

    async def detail(self):
        guard = self.guard()
        if guard is not None:
            return guard
        try:
            args = request.query
            data = await asyncio.to_thread(
                self.plugin.store.panel_detail,
                args.get("layer", "short"),
                int(args.get("id", "0")),
            )
            if data is None:
                return JSONResponse(
                    {"status": "error", "message": "记录不存在"}, status_code=404
                )
            return self.ok(data)
        except (ValueError, TypeError):
            return self.error("记录参数无效")
