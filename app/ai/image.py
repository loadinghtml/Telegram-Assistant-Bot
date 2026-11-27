"""OpenAI 图片生成 —— /v1/images/generations。"""
from __future__ import annotations

from typing import Any

from app.ai.client import ResponsesClient
from app.logging import get_logger

log = get_logger("ai.image")

_ASPECT_TO_SIZE = {
    "1:1": "1024x1024",
    "16:9": "1536x1024",
    "4:3": "1536x1024",
    "9:16": "1024x1536",
    "3:4": "1024x1536",
}


class OpenAIImageAPI:
    def __init__(self, client: ResponsesClient, model: str = "gpt-image-1") -> None:
        self._client = client
        self._model = model

    async def generate(
        self,
        prompt: str,
        *,
        aspect_ratio: str = "1:1",
        n: int = 1,
        model: str | None = None,
    ) -> list[str]:
        """生成图片,返回 URL 或 data URL 列表。"""
        size = _ASPECT_TO_SIZE.get(aspect_ratio, "1024x1024")
        payload: dict[str, Any] = {
            "model": model or self._model,
            "prompt": prompt,
            "n": max(1, min(int(n), 4)),
            "size": size,
        }
        log.info("OpenAI生图请求", 模型=payload["model"], 尺寸=size, 张数=payload["n"])
        data = await self._client.post("/images/generations", payload)
        results: list[str] = []
        for item in data.get("data") or []:
            if not isinstance(item, dict):
                continue
            if item.get("url"):
                results.append(item["url"])
            elif item.get("b64_json"):
                results.append(f"data:image/png;base64,{item['b64_json']}")
        return results
