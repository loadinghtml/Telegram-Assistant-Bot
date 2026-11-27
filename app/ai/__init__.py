"""AI 对话客户端抽象 —— OpenAI Responses API v1 (兼容 OpenAI 与 sub2api 反重力)。"""
from app.ai.client import (
    AllResponsesKeysFailedError,
    ResponsesAPIError,
    ResponsesClient,
)
from app.ai.responses import ResponsesChatAPI

__all__ = [
    "AllResponsesKeysFailedError",
    "ResponsesAPIError",
    "ResponsesChatAPI",
    "ResponsesClient",
]
