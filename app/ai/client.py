"""OpenAI Responses v1 HTTP 客户端 —— 多 API Key fallback + SSE 流式 + 错误映射。

兼容 OpenAI 官方 `/v1/responses` 与 sub2api 网关(OpenAI / Antigravity 反重力渠道)。
Key 调度策略与 MiniMaxClient 保持一致:
- 支持逗号分隔填写多个 Key
- 每个 Key 失败后重试 1 次(共 2 次尝试),再失败切换下一个 Key
- 4xx 参数/内容类错误(非 401/403/429)不重试不换 Key,立即抛出
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.logging import get_logger
from app.minimax.client import mask_key

log = get_logger("ai.client")


def _parse_openai_error(body_text: str) -> tuple[str, str]:
    """从 OpenAI / sub2api 错误响应体解析 (code, message)。"""
    try:
        data = json.loads(body_text)
    except (json.JSONDecodeError, ValueError):
        return "", body_text[:200]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("type") or "")
            msg = str(err.get("message") or "")
            return code, msg or body_text[:200]
        if data.get("message"):
            return str(data.get("code") or ""), str(data["message"])
    return "", body_text[:200]


class ResponsesAPIError(Exception):
    """OpenAI Responses API / sub2api 业务或 HTTP 错误。"""

    def __init__(
        self,
        status_code: int,
        msg: str,
        *,
        code: str = "",
        retryable: bool = False,
    ) -> None:
        self.status_code = status_code
        self.msg = msg
        self.code = code
        self.retryable = retryable
        super().__init__(f"ResponsesAPI错误 status={status_code} code={code} msg={msg}")

    def user_message(self) -> str:
        """面向用户的中文提示。"""
        if self.status_code in (401, 403):
            return "❌ AI 服务鉴权失败,请检查 API Key 配置。"
        if self.status_code == 429:
            return "⏳ AI 服务请求过于频繁(429 限流),请稍后再试。"
        if "safety" in self.code.lower() or "content_policy" in self.code.lower():
            return "🚫 抱歉,本次内容触发了安全策略限制,换个说法再试试看哦。"
        return f"❌ AI 服务错误({self.status_code}):{self.msg[:180]}"


class AllResponsesKeysFailedError(Exception):
    """所有 API Key(各重试 1 次)全部失败。"""

    def __init__(self, endpoint: str, attempts: list[dict[str, Any]]) -> None:
        self.endpoint = endpoint
        self.attempts = attempts
        lines = "; ".join(
            f"Key#{a['key_index']}({a['key']}) 第{a['attempt']}次: {a['error']}"
            for a in attempts
        )
        super().__init__(f"所有 AI API Key 均调用失败 [{endpoint}]: {lines}")

    def user_message(self) -> str:
        n_keys = len({a["key_index"] for a in self.attempts})
        return (
            f"❌ AI 服务调用失败:已尝试全部 {n_keys} 个 API Key"
            f"(每个重试 1 次,共 {len(self.attempts)} 次尝试),均未成功。"
            f"请稍后再试或联系管理员检查 Key / Base URL 配置。"
        )


class ResponsesClient:
    """httpx 单例 + 多 Key fallback,专用于 OpenAI Responses v1 接口。"""

    RETRIES_PER_KEY = 1

    def __init__(
        self,
        api_keys: list[str],
        base_url: str = "https://api.openai.com/v1",
        *,
        timeout_s: float = 120.0,
        max_connections: int = 100,
    ) -> None:
        if not api_keys:
            raise ValueError("至少需要配置一个 OPENAI_API_KEYS")
        self._keys = list(api_keys)
        self._base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=max_connections),
        )
        log.info("Responses客户端已初始化", Key数量=len(self._keys),
                 Key列表=[mask_key(k) for k in self._keys], 基础地址=self._base_url)

    @property
    def key_count(self) -> int:
        return len(self._keys)

    async def close(self) -> None:
        await self._http.aclose()
        log.info("Responses客户端已关闭")

    @staticmethod
    def _headers(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    @staticmethod
    def _raise_for_status(status_code: int, body_text: str) -> None:
        code, emsg = _parse_openai_error(body_text)
        if status_code in (401, 403):
            raise ResponsesAPIError(
                status_code, emsg or f"HTTP {status_code} 鉴权被拒",
                code=code, retryable=True,
            )
        if status_code == 429:
            raise ResponsesAPIError(
                status_code, emsg or "HTTP 429 限流",
                code=code, retryable=True,
            )
        if status_code >= 500:
            raise ResponsesAPIError(
                status_code, emsg or f"HTTP {status_code} 服务端错误",
                code=code, retryable=True,
            )
        raise ResponsesAPIError(
            status_code, emsg or f"HTTP {status_code} 请求错误",
            code=code, retryable=False,
        )

    async def post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """多 Key fallback JSON POST 请求。"""
        attempts: list[dict[str, Any]] = []
        url = f"{self._base_url}{endpoint}"
        for key_idx, key in enumerate(self._keys, start=1):
            for attempt in range(1, self.RETRIES_PER_KEY + 2):
                t0 = time.monotonic()
                try:
                    resp = await self._http.post(
                        url, headers=self._headers(key), json=payload,
                    )
                    if resp.status_code >= 400:
                        self._raise_for_status(resp.status_code, resp.text)
                    data = resp.json()
                    log.info("Responses请求成功", 接口=endpoint, Key序号=key_idx,
                             Key=mask_key(key), 尝试=attempt,
                             耗时毫秒=round((time.monotonic() - t0) * 1000))
                    return data
                except ResponsesAPIError as e:
                    if not e.retryable:
                        log.error("Responses请求级错误(不重试不换Key)", 接口=endpoint,
                                  Key序号=key_idx, 状态码=e.status_code,
                                  错误码=e.code, 详情=e.msg)
                        raise
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt, "error": str(e)})
                    log.warning("Responses调用失败", 接口=endpoint, Key序号=key_idx,
                                Key=mask_key(key), 尝试=attempt, 状态码=e.status_code,
                                详情=e.msg)
                except (httpx.TimeoutException, httpx.HTTPError) as e:
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt,
                                     "error": f"{type(e).__name__}: {e}"})
                    log.warning("Responses网络异常", 接口=endpoint, Key序号=key_idx,
                                Key=mask_key(key), 尝试=attempt,
                                异常类型=type(e).__name__, 详情=str(e))
                if attempt == 1:
                    await asyncio.sleep(0.5)
        raise AllResponsesKeysFailedError(endpoint, attempts)

    async def post_bytes(self, endpoint: str, payload: dict[str, Any]) -> bytes:
        """多 Key fallback 二进制 POST 请求(用于 /audio/speech 等返回音频流的接口)。"""
        attempts: list[dict[str, Any]] = []
        url = f"{self._base_url}{endpoint}"
        for key_idx, key in enumerate(self._keys, start=1):
            for attempt in range(1, self.RETRIES_PER_KEY + 2):
                t0 = time.monotonic()
                try:
                    resp = await self._http.post(
                        url, headers=self._headers(key), json=payload,
                    )
                    if resp.status_code >= 400:
                        self._raise_for_status(resp.status_code, resp.text)
                    log.info("Responses二进制请求成功", 接口=endpoint, Key序号=key_idx,
                             Key=mask_key(key), 尝试=attempt,
                             字节数=len(resp.content),
                             耗时毫秒=round((time.monotonic() - t0) * 1000))
                    return resp.content
                except ResponsesAPIError as e:
                    if not e.retryable:
                        raise
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt, "error": str(e)})
                except (httpx.TimeoutException, httpx.HTTPError) as e:
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt,
                                     "error": f"{type(e).__name__}: {e}"})
                if attempt == 1:
                    await asyncio.sleep(0.5)
        raise AllResponsesKeysFailedError(endpoint, attempts)

    async def stream_sse(
        self, endpoint: str, payload: dict[str, Any],
    ) -> AsyncIterator[dict[str, Any]]:
        """流式 POST,逐条 yield SSE data JSON。"""
        attempts: list[dict[str, Any]] = []
        url = f"{self._base_url}{endpoint}"
        for key_idx, key in enumerate(self._keys, start=1):
            for attempt in range(1, self.RETRIES_PER_KEY + 2):
                t0 = time.monotonic()
                yielded_any = False
                try:
                    async with self._http.stream(
                        "POST", url, headers=self._headers(key), json=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", "replace")
                            self._raise_for_status(resp.status_code, body)
                        async for line in resp.aiter_lines():
                            line = line.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                log.info("Responses流式请求完成", 接口=endpoint,
                                         Key序号=key_idx,
                                         耗时毫秒=round((time.monotonic() - t0) * 1000))
                                return
                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                log.warning("SSE数据块JSON解析失败", 接口=endpoint,
                                            原始内容=raw[:200])
                                continue
                            if not yielded_any:
                                yielded_any = True
                                log.info("Responses流式首块到达", 接口=endpoint,
                                         Key序号=key_idx, Key=mask_key(key), 尝试=attempt,
                                         首块毫秒=round((time.monotonic() - t0) * 1000))
                            yield chunk
                    log.info("Responses流式请求结束", 接口=endpoint, Key序号=key_idx,
                             耗时毫秒=round((time.monotonic() - t0) * 1000))
                    return
                except ResponsesAPIError as e:
                    if yielded_any or not e.retryable:
                        raise
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt, "error": str(e)})
                    log.warning("Responses流式调用失败", 接口=endpoint, Key序号=key_idx,
                                Key=mask_key(key), 尝试=attempt, 状态码=e.status_code,
                                详情=e.msg)
                except (httpx.TimeoutException, httpx.HTTPError) as e:
                    if yielded_any:
                        raise
                    attempts.append({"key_index": key_idx, "key": mask_key(key),
                                     "attempt": attempt,
                                     "error": f"{type(e).__name__}: {e}"})
                    log.warning("Responses流式网络异常", 接口=endpoint, Key序号=key_idx,
                                Key=mask_key(key), 尝试=attempt,
                                异常类型=type(e).__name__, 详情=str(e))
                if attempt == 1:
                    await asyncio.sleep(0.5)
        raise AllResponsesKeysFailedError(endpoint, attempts)
