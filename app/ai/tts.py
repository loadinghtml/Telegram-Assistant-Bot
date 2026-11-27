"""OpenAI 语音合成 —— /v1/audio/speech。"""
from __future__ import annotations

from typing import Any

from app.ai.client import ResponsesClient
from app.logging import get_logger

log = get_logger("ai.tts")

OPENAI_VOICES = frozenset({
    "alloy", "ash", "ballad", "coral", "echo",
    "fable", "nova", "onyx", "sage", "shimmer", "verse",
})


class OpenAITTSAPI:
    def __init__(
        self,
        client: ResponsesClient,
        model: str = "gpt-4o-mini-tts",
        *,
        default_voice: str = "alloy",
    ) -> None:
        self._client = client
        self._model = model
        self._default_voice = default_voice if default_voice in OPENAI_VOICES else "alloy"

    async def synthesize(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        audio_format: str = "mp3",
        model: str | None = None,
    ) -> tuple[bytes, str | None, int]:
        """合成语音,返回 (audio_bytes, None, 0)。"""
        voice = voice_id if voice_id in OPENAI_VOICES else self._default_voice
        payload: dict[str, Any] = {
            "model": model or self._model,
            "input": text,
            "voice": voice,
            "response_format": audio_format,
        }
        log.info("OpenAI语音合成请求", 模型=payload["model"], 音色=voice, 字数=len(text))
        audio_bytes = await self._client.post_bytes("/audio/speech", payload)
        return audio_bytes, None, 0
