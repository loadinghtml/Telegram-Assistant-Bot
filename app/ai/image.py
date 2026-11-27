"""图片生成 —— 兼容 OpenAI /v1/images/generations 与反重力 Gemini /v1/responses。"""
from __future__ import annotations

import re
from typing import Any

from app.ai.client import ResponsesAPIError, ResponsesClient
from app.ai.responses import extract_output_text
from app.logging import get_logger

log = get_logger("ai.image")

_ASPECT_TO_SIZE = {
    "1:1": "1024x1024",
    "16:9": "1536x1024",
    "4:3": "1536x1024",
    "9:16": "1024x1536",
    "3:4": "1024x1536",
}

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((data:image/[^)\s]+|https?://[^)\s]+)\)")
_DATA_IMAGE_RE = re.compile(r"(data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+)")


def extract_images_from_text(text: str) -> list[str]:
    """从 Responses 文本输出中提取 Markdown 图片或 data:image/... URL。"""
    urls = _MD_IMAGE_RE.findall(text)
    if urls:
        return urls
    return _DATA_IMAGE_RE.findall(text)


class OpenAIImageAPI:
    def __init__(self, client: ResponsesClient, model: str = "gpt-image-1") -> None:
        self._client = client
        self._model = model

    async def _generate_via_responses(
        self, prompt: str, *, model: str, aspect_ratio: str,
    ) -> list[str]:
        hint = f" (aspect ratio {aspect_ratio})" if aspect_ratio and aspect_ratio != "1:1" else ""
        payload: dict[str, Any] = {
            "model": model,
            "instructions": "Generate and return the requested image directly.",
            "input": f"Generate an image{hint}: {prompt}",
            "stream": False,
            "store": False,
        }
        log.info("Responses生图请求", 模型=model, 宽高比=aspect_ratio)
        data = await self._client.post("/responses", payload)
        text = extract_output_text(data)
        return extract_images_from_text(text)

    async def generate(
        self,
        prompt: str,
        *,
        aspect_ratio: str = "1:1",
        n: int = 1,
        model: str | None = None,
    ) -> list[str]:
        """生成图片,返回 URL 或 data URL 列表。"""
        mdl = model or self._model
        if mdl.startswith("gemini-"):
            return await self._generate_via_responses(
                prompt, model=mdl, aspect_ratio=aspect_ratio,
            )

        size = _ASPECT_TO_SIZE.get(aspect_ratio, "1024x1024")
        payload: dict[str, Any] = {
            "model": mdl,
            "prompt": prompt,
            "n": max(1, min(int(n), 4)),
            "size": size,
        }
        log.info("OpenAI生图请求", 模型=mdl, 尺寸=size, 张数=payload["n"])
        try:
            data = await self._client.post("/images/generations", payload)
        except ResponsesAPIError as e:
            if e.status_code == 404:
                log.info("Images接口返回404,回退到Responses生图", 模型=mdl)
                return await self._generate_via_responses(
                    prompt, model=mdl, aspect_ratio=aspect_ratio,
                )
            raise

        results: list[str] = []
        for item in data.get("data") or []:
            if not isinstance(item, dict):
                continue
            if item.get("url"):
                results.append(item["url"])
            elif item.get("b64_json"):
                results.append(f"data:image/png;base64,{item['b64_json']}")
        return results
