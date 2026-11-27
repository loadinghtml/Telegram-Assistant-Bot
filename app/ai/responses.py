"""OpenAI Responses v1 对话适配器 —— /v1/responses(多模态 + 流式 + 工具调用)。

参考 sub2api / OpenAI Responses API v1 规范:
- 端点: POST /responses
- 系统提示提取到顶层 `instructions`,避免上游拒绝 input 中的 role=system
- 历史工具调用转为 `function_call` / `function_call_output` 项
- 多模态 `image_url` 对象转为 `{"type": "input_image", "image_url": "<url>"}`
- `tools` 转为 Responses API 扁平结构 `{"type": "function", "name": ..., ...}`
- 默认 `store=False`,兼容无状态代理与多 Key 轮换
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.ai.client import ResponsesAPIError, ResponsesClient
from app.logging import get_logger
from app.minimax.chat import ChatStreamEvent, ToolCallDelta

log = get_logger("ai.responses")


def _convert_content_parts(role: str, content: Any) -> Any:
    """将 Chat Completions 风格的多模态 content 转为 Responses API 格式。"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content) if content is not None else ""

    text_type = "output_text" if role == "assistant" else "input_text"
    parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append({"type": text_type, "text": str(block)})
            continue
        btype = block.get("type", "")
        if btype in ("text", "input_text", "output_text"):
            parts.append({"type": text_type, "text": block.get("text", "")})
        elif btype == "image_url":
            img = block.get("image_url")
            url = img.get("url", "") if isinstance(img, dict) else str(img or "")
            if url:
                parts.append({"type": "input_image", "image_url": url})
        elif btype == "input_image":
            img = block.get("image_url")
            url = img.get("url", "") if isinstance(img, dict) else str(img or "")
            if url:
                parts.append({"type": "input_image", "image_url": url})
        else:
            parts.append(block)
    return parts


def messages_to_responses_input(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """把 Chat Completions `messages` 转换为 `(instructions, input_items)`。"""
    instructions_parts: list[str] = []
    input_items: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role in ("system", "developer"):
            if isinstance(content, str) and content.strip():
                instructions_parts.append(content.strip())
            elif isinstance(content, list):
                joined = "\n".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("text")
                ).strip()
                if joined:
                    instructions_parts.append(joined)
            continue

        if role == "tool":
            input_items.append({
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id") or "",
                "output": content if isinstance(content, str) else str(content or ""),
            })
            continue

        if role == "assistant" and msg.get("tool_calls"):
            if content:
                input_items.append({
                    "role": "assistant",
                    "content": _convert_content_parts("assistant", content),
                })
            for i, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function") or {}
                input_items.append({
                    "type": "function_call",
                    "call_id": tc.get("id") or f"call_{i}",
                    "name": fn.get("name") or tc.get("name") or "",
                    "arguments": fn.get("arguments") or tc.get("arguments") or "{}",
                })
            continue

        converted = _convert_content_parts(role, content)
        if converted or converted == "":
            input_items.append({"role": role, "content": converted})

    instructions = "\n\n".join(instructions_parts) if instructions_parts else None
    return instructions, input_items


def tools_to_responses(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """将 Chat Completions 嵌套工具 schema 转为 Responses API 扁平格式。"""
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            item: dict[str, Any] = {
                "type": "function",
                "name": fn["name"],
            }
            if fn.get("description"):
                item["description"] = fn["description"]
            if "parameters" in fn:
                item["parameters"] = fn["parameters"]
            out.append(item)
        else:
            out.append(tool)
    return out


def extract_output_text(data: dict[str, Any]) -> str:
    """从非流式 /v1/responses 响应中提取助手文本。"""
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    texts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    txt = part.get("text", "")
                    if txt:
                        texts.append(txt)
    return "".join(texts)


class ResponsesChatAPI:
    """实现与 `app.minimax.chat.ChatAPI` 相同接口的 OpenAI Responses v1 适配器。"""

    def __init__(
        self,
        client: ResponsesClient,
        model: str = "gpt-4o",
        *,
        reasoning_effort: str = "",
    ) -> None:
        self._client = client
        self._model = model
        self._reasoning_effort = reasoning_effort.strip().lower()

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None,
        max_output_tokens: int,
        stream: bool,
        tools: list[dict[str, Any]] | None = None,
        allow_reasoning: bool = True,
    ) -> dict[str, Any]:
        instructions, input_items = messages_to_responses_input(messages)
        payload: dict[str, Any] = {
            "model": model or self._model,
            "input": input_items,
            "stream": stream,
            "store": False,
            "max_output_tokens": max_output_tokens,
        }
        if instructions:
            payload["instructions"] = instructions
        converted_tools = tools_to_responses(tools)
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = "auto"
        if allow_reasoning and self._reasoning_effort in ("low", "medium", "high"):
            payload["reasoning"] = {
                "effort": self._reasoning_effort,
                "summary": "auto",
            }
        return payload

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_completion_tokens: int = 8192,
        thinking: str = "adaptive",
    ) -> AsyncIterator[ChatStreamEvent]:
        """流式对话(POST /responses)。产出归一化 ChatStreamEvent。"""
        payload = self._build_payload(
            messages,
            model=model,
            max_output_tokens=max_completion_tokens,
            stream=True,
            tools=tools,
            allow_reasoning=(thinking != "disabled"),
        )
        log.info("Responses流式请求", 模型=payload["model"], 输入项数=len(payload["input"]),
                 工具数=len(payload.get("tools") or []))

        # key: item_id 或 str(output_index) -> ToolCallDelta
        pending_tools: dict[str, ToolCallDelta] = {}
        tool_order: list[str] = []
        usage_emitted = False

        async for event in self._client.stream_sse("/responses", payload):
            etype = event.get("type", "")

            if etype == "response.output_text.delta":
                delta = event.get("delta", "")
                if delta:
                    yield ChatStreamEvent(kind="content", text=delta)

            elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                delta = event.get("delta", "")
                if delta:
                    yield ChatStreamEvent(kind="reasoning", text=delta)

            elif etype == "response.output_item.added":
                item = event.get("item") or {}
                if item.get("type") == "function_call":
                    key = str(item.get("id") or event.get("output_index", len(tool_order)))
                    if key not in pending_tools:
                        tool_order.append(key)
                    pending_tools[key] = ToolCallDelta(
                        id=item.get("call_id") or item.get("id") or "",
                        name=item.get("name") or "",
                        arguments=item.get("arguments") or "",
                    )

            elif etype == "response.function_call_arguments.delta":
                key = str(event.get("item_id") or event.get("output_index", 0))
                slot = pending_tools.get(key)
                if slot is None:
                    tool_order.append(key)
                    slot = ToolCallDelta()
                    pending_tools[key] = slot
                delta = event.get("delta", "")
                if delta:
                    slot.arguments += delta

            elif etype == "response.output_item.done":
                item = event.get("item") or {}
                if item.get("type") == "function_call":
                    key = str(item.get("id") or event.get("output_index", 0))
                    slot = pending_tools.get(key)
                    if slot is None:
                        tool_order.append(key)
                        slot = ToolCallDelta()
                        pending_tools[key] = slot
                    if item.get("call_id") or item.get("id"):
                        slot.id = item.get("call_id") or item.get("id")
                    if item.get("name"):
                        slot.name = item["name"]
                    if item.get("arguments") and not slot.arguments:
                        slot.arguments = item["arguments"]

            elif etype in ("response.completed", "response.done"):
                resp = event.get("response") or {}
                usage = resp.get("usage") or {}
                total = usage.get("total_tokens") or (
                    (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
                )
                if total and not usage_emitted:
                    usage_emitted = True
                    yield ChatStreamEvent(kind="usage", total_tokens=int(total))
                # 兜底:若某些网关未发 delta/added 而只在 completed 中返回 function_call
                if not pending_tools:
                    for idx, item in enumerate(resp.get("output") or []):
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            k = str(item.get("id") or idx)
                            tool_order.append(k)
                            pending_tools[k] = ToolCallDelta(
                                id=item.get("call_id") or item.get("id") or f"call_{idx}",
                                name=item.get("name") or "",
                                arguments=item.get("arguments") or "{}",
                            )

            elif etype in ("error", "response.failed"):
                err = event.get("error") or (event.get("response") or {}).get("error") or {}
                msg = err.get("message") or str(event)[:200]
                code = str(err.get("code") or "")
                raise ResponsesAPIError(500, msg, code=code, retryable=False)

        if pending_tools:
            calls = [pending_tools[k] for k in tool_order if k in pending_tools]
            log.info("模型发起工具调用", 工具数=len(calls), 工具列表=[c.name for c in calls])
            yield ChatStreamEvent(kind="tool_calls", tool_calls=calls, finish_reason="tool_calls")
            yield ChatStreamEvent(kind="finish", finish_reason="tool_calls")
        else:
            yield ChatStreamEvent(kind="finish", finish_reason="stop")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_completion_tokens: int = 2048,
    ) -> str:
        """非流式补全(用于摘要压缩、记忆抽取等内部调用)。"""
        payload = self._build_payload(
            messages,
            model=model,
            max_output_tokens=max_completion_tokens,
            stream=False,
            allow_reasoning=False,
        )
        log.info("Responses非流式请求", 模型=payload["model"], 输入项数=len(payload["input"]))
        data = await self._client.post("/responses", payload)
        return extract_output_text(data)
