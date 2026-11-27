"""OpenAI Responses v1 客户端与适配器单元测试。"""
from __future__ import annotations

import json

import httpx
import pytest

from app.ai.client import (
    AllResponsesKeysFailedError,
    ResponsesAPIError,
    ResponsesClient,
)
from app.ai.image import OpenAIImageAPI
from app.ai.responses import (
    ResponsesChatAPI,
    extract_output_text,
    messages_to_responses_input,
    tools_to_responses,
)
from app.ai.tts import OpenAITTSAPI
from app.config import Settings
from app.core.tools import filter_tools


def test_messages_to_responses_input_converts_system_multimodal_and_tools():
    messages = [
        {"role": "system", "content": "你是可爱助理"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看看这张图"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query":"news"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "搜索结果"},
    ]

    instructions, items = messages_to_responses_input(messages)
    assert instructions == "你是可爱助理"
    assert items == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "看看这张图"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
            ],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "web_search",
            "arguments": '{"query":"news"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "搜索结果",
        },
    ]


def test_tools_to_responses_flattens_schema():
    chat_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "获取时间",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    flat = tools_to_responses(chat_tools)
    assert flat == [
        {
            "type": "function",
            "name": "get_current_time",
            "description": "获取时间",
            "parameters": {"type": "object", "properties": {}},
        }
    ]


def test_extract_output_text():
    assert extract_output_text({"output_text": "hello"}) == "hello"
    data = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "第一段"},
                    {"type": "output_text", "text": "第二段"},
                ],
            }
        ]
    }
    assert extract_output_text(data) == "第一段第二段"


async def test_responses_stream_chat_text_reasoning_and_tool_calls():
    sse_lines = [
        'data: {"type":"response.reasoning_summary_text.delta","delta":"先思考"}',
        'data: {"type":"response.output_text.delta","delta":"你好"}',
        'data: {"type":"response.output_item.added","output_index":1,"item":{"id":"fc_1","type":"function_call","call_id":"call_99","name":"get_current_time","arguments":""}}',
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"tz\\":\\"Asia/Shanghai\\"}"}',
        'data: {"type":"response.output_item.done","output_index":1,"item":{"id":"fc_1","type":"function_call","call_id":"call_99","name":"get_current_time","arguments":"{\\"tz\\":\\"Asia/Shanghai\\"}"}}',
        'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":15,"total_tokens":25}}}',
        "data: [DONE]",
    ]
    body = "\n\n".join(sse_lines) + "\n"

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = ResponsesClient(["sk-test"], "https://sub2api.example.com/v1")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = ResponsesChatAPI(client, "gemini-2.5-pro", reasoning_effort="medium")

    events = []
    async for ev in api.stream_chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}],
    ):
        events.append(ev)
    await client.close()

    assert captured["url"] == "https://sub2api.example.com/v1/responses"
    assert captured["payload"]["instructions"] == "sys"
    assert captured["payload"]["store"] is False
    assert captured["payload"]["reasoning"] == {"effort": "medium", "summary": "auto"}

    kinds = [e.kind for e in events]
    assert kinds == ["reasoning", "content", "usage", "tool_calls", "finish"]
    assert events[0].text == "先思考"
    assert events[1].text == "你好"
    assert events[2].total_tokens == 25
    assert events[3].tool_calls[0].id == "call_99"
    assert events[3].tool_calls[0].name == "get_current_time"
    assert events[3].tool_calls[0].arguments == '{"tz":"Asia/Shanghai"}'


async def test_responses_client_key_fallback_and_non_retryable():
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["authorization"])
        if request.headers["authorization"] == "Bearer sk-1":
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, json={"output_text": "ok"})

    client = ResponsesClient(["sk-1", "sk-2"], "https://api.openai.com/v1")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    api = ResponsesChatAPI(client, "gpt-4o-mini")
    out = await api.complete([{"role": "user", "content": "ping"}])
    await client.close()

    assert out == "ok"
    assert seen_auth == ["Bearer sk-1", "Bearer sk-1", "Bearer sk-2"]

    def bad_request(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"code": "invalid_request", "message": "bad"}})

    client2 = ResponsesClient(["sk-1", "sk-2"], "https://api.openai.com/v1")
    client2._http = httpx.AsyncClient(transport=httpx.MockTransport(bad_request))
    with pytest.raises(ResponsesAPIError):
        await client2.post("/responses", {"model": "gpt-4o", "input": []})
    await client2.close()


def test_settings_validation_and_filter_tools():
    s = Settings(bot_token="123:ABC", mode="polling", ai_provider="responses", openai_api_keys="sk-1")
    assert s.validate_for_startup() == []

    s_missing = Settings(bot_token="123:ABC", mode="polling", ai_provider="responses", openai_api_keys="")
    assert len(s_missing.validate_for_startup()) == 1

    no_media = filter_tools(enable_memory=True, enable_media=False)
    names = {t["function"]["name"] for t in no_media}
    assert "web_search" in names
    assert "generate_image" in names
    assert "synthesize_speech" in names
    assert "generate_video" not in names
    assert "generate_music" not in names

    hidden = filter_tools(enable_memory=True, enable_media=False,
                          enable_image=False, enable_tts=False)
    hidden_names = {t["function"]["name"] for t in hidden}
    assert "generate_image" not in hidden_names
    assert "synthesize_speech" not in hidden_names


async def test_gemini_responses_image_generation():
    def gemini_img_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gemini-3.1-flash-image"
        return httpx.Response(200, json={
            "output": [{
                "type": "message",
                "content": [{
                    "type": "output_text",
                    "text": "![image](data:image/jpeg;base64,/9j/4AAQ)",
                }],
            }],
        })

    c = ResponsesClient(["sk-1"], "https://sub2api.example.com/v1")
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(gemini_img_handler))
    img_api = OpenAIImageAPI(c, "gemini-3.1-flash-image")
    urls = await img_api.generate("a red apple", aspect_ratio="16:9")
    await c.close()
    assert urls == ["data:image/jpeg;base64,/9j/4AAQ"]


async def test_openai_image_and_tts_adapters():
    def img_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/v1/images/generations"
        assert body["size"] == "1536x1024"
        return httpx.Response(200, json={"data": [{"b64_json": "QUFB"}]})

    c1 = ResponsesClient(["sk-1"], "https://api.openai.com/v1")
    c1._http = httpx.AsyncClient(transport=httpx.MockTransport(img_handler))
    img_api = OpenAIImageAPI(c1, "gpt-image-1")
    urls = await img_api.generate("a cat", aspect_ratio="16:9", n=1)
    await c1.close()
    assert urls == ["data:image/png;base64,QUFB"]

    def tts_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/v1/audio/speech"
        assert body["voice"] == "alloy"
        return httpx.Response(200, content=b"ID3mp3bytes")

    c2 = ResponsesClient(["sk-1"], "https://api.openai.com/v1")
    c2._http = httpx.AsyncClient(transport=httpx.MockTransport(tts_handler))
    tts_api = OpenAITTSAPI(c2, "gpt-4o-mini-tts", default_voice="alloy")
    audio, url, dur = await tts_api.synthesize("你好世界", voice_id="invalid_voice")
    await c2.close()
    assert audio == b"ID3mp3bytes"
    assert url is None
    assert dur == 0
