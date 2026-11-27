"""应用配置 —— pydantic-settings 读取 .env。

MiniMax API Key 支持配置多个(逗号分隔),按顺序 fallback:
每个 key 失败后重试 1 次,再失败切换下一个 key,全部失败才向用户报错。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ── Telegram ───────────────────────────────────────────────
    bot_token: str = ""
    webhook_host: str = ""
    webhook_secret: str = "secret"
    mode: str = "webhook"  # webhook | polling
    superadmin_ids: str = ""

    # ── AI 对话与媒体提供商 (OpenAI Responses v1 / sub2api) ──────
    ai_provider: str = "responses"
    openai_api_keys: str = ""
    openai_api_key: str = ""  # 兼容单 Key 变量 OPENAI_API_KEY
    openai_base_url: str = "https://api.openai.com/v1"
    openai_reasoning_effort: str = ""  # "" | low | medium | high
    openai_tts_voice: str = "alloy"

    # ── 兼容保留字段(已停用 MiniMax API) ───────────────────────
    minimax_api_keys: str = ""
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimaxi.com/v1"
    mmx_callback_url: str = ""
    mmx_callback_secret: str = ""

    # ── 模型 ───────────────────────────────────────────────────
    model_chat: str = "gpt-4o"
    model_summary: str = "gpt-4o-mini"
    model_tts: str = "gpt-4o-mini-tts"
    model_image: str = "gpt-image-1"
    model_video: str = ""
    model_music: str = ""

    # ── 搜索 / 抓取 ────────────────────────────────────────────
    firecrawl_api_key: str = ""
    brave_api_key: str = ""
    search_order: str = "duckduckgo,firecrawl,brave"
    search_result_count: int = 5
    search_retry: int = 1
    minimax_search_timeout_s: float = 15.0
    firecrawl_timeout_s: float = 15.0
    brave_timeout_s: float = 8.0
    ddg_timeout_s: float = 8.0

    # ── 时间 ───────────────────────────────────────────────────
    default_tz: str = "Asia/Shanghai"

    # ── 鉴权 / 配额 ────────────────────────────────────────────
    permission_denied_text: str = "⛔ Permission Denied"
    default_quota_mode: str = "tokens"  # tokens | calls
    default_quota_limit: int = 200_000  # -1 = 无限
    default_quota_period: str = "day"  # day | month | total
    gen_call_weights: str = "image:1,video:5,music:5,tts:1,voice_clone:1,voice_design:1,search:1,fetch:1"

    # ── 并发 / 背压 ────────────────────────────────────────────
    max_concurrent_chats: int = 32
    max_concurrent_generations: int = 8
    per_user_concurrency: int = 3
    tg_global_send_rate: float = 28.0  # msg/s
    worker_poll_interval_s: float = 5.0
    httpx_max_connections: int = 100

    # ── 行为 / 存储 ────────────────────────────────────────────
    default_token_budget: int = 128_000
    compact_trigger_ratio: float = 0.6
    # Guest 上下文自动清空:Guest 召唤超过此分钟数无活动时,下次进入管道先清空。
    # 0 = 禁用。Private/Group 不受影响(由 compaction + /reset 管理)。
    auto_clear_minutes: int = 30
    # 编辑节流(按场景,贴近 Telegram 硬限避免 429):
    #   单聊/Guest inline ≤1 条/秒 → EDIT_THROTTLE_MS=1000
    #   群聊 ≤20 条/分钟 ≈3 秒/次 → GROUP_EDIT_THROTTLE_MS=3000
    # 该间隔是「同一消息任意两次编辑(内容更新或状态行切换)的最短间隔」,
    # 由统一轮询循环强制执行。
    edit_throttle_ms: int = 1000
    group_edit_throttle_ms: int = 3000
    # typing 状态刷新间隔:status 维持约 5 秒,留 1 秒余量
    typing_refresh_s: float = 4.0
    db_path: str = "./data/bot.db"
    sqlite_wal: bool = True
    log_level: str = "INFO"

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("webhook", "polling"):
            raise ValueError(f"MODE 必须是 webhook 或 polling,当前值: {v!r}")
        return v

    @field_validator("ai_provider")
    @classmethod
    def _check_ai_provider(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("responses", "minimax"):
            raise ValueError(f"AI_PROVIDER 必须是 responses 或 minimax,当前值: {v!r}")
        return v

    @model_validator(mode="after")
    def _merge_legacy_key(self) -> Settings:
        # 旧的单 Key 变量并入多 Key 列表(若多 Key 未配置)
        if not self.minimax_api_keys.strip() and self.minimax_api_key.strip():
            self.minimax_api_keys = self.minimax_api_key.strip()
        if not self.openai_api_keys.strip() and self.openai_api_key.strip():
            self.openai_api_keys = self.openai_api_key.strip()
        return self

    def validate_for_startup(self) -> list[str]:
        """启动前的强校验。返回错误消息列表(空 = 通过)。

        与 pydantic 字段校验区分:这些是"配置虽合法但不安全/不完整"的检查,
        由 main.py 在启动时调用,任一非空即拒绝启动。
        """
        errors: list[str] = []
        if not self.bot_token.strip():
            errors.append("缺少 BOT_TOKEN(复制 .env.example 为 .env 并填写)")
        if not self.openai_keys:
            errors.append("缺少 OPENAI_API_KEYS(或 OPENAI_API_KEY)")
        if self.mode == "webhook":
            if not self.webhook_host.strip():
                errors.append("webhook 模式必须配置 WEBHOOK_HOST(TLS 由反代提供)")
            secret = self.webhook_secret.strip()
            if not secret or secret == "secret":
                errors.append(
                    "webhook 模式必须配置足够随机的 WEBHOOK_SECRET"
                    "(不能为空或默认值 'secret',否则 webhook 入口可被伪造)")
        return errors

    # ── 派生属性 ───────────────────────────────────────────────
    @staticmethod
    def _split_keys(raw_keys: str) -> list[str]:
        seen: set[str] = set()
        keys: list[str] = []
        for raw in raw_keys.split(","):
            k = raw.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
        return keys

    @property
    def openai_keys(self) -> list[str]:
        """解析后的 OpenAI / sub2api API Key 列表(已去空白、去重、保持顺序)。"""
        return self._split_keys(self.openai_api_keys)

    @property
    def minimax_keys(self) -> list[str]:
        """解析后的 MiniMax API Key 列表(已去空白、去重、保持顺序)。"""
        return self._split_keys(self.minimax_api_keys)

    @property
    def superadmin_id_list(self) -> list[int]:
        out: list[int] = []
        for raw in self.superadmin_ids.split(","):
            raw = raw.strip()
            if raw:
                try:
                    out.append(int(raw))
                except ValueError:
                    continue
        return out

    @property
    def search_order_list(self) -> list[str]:
        return [p.strip().lower() for p in self.search_order.split(",") if p.strip()]

    @property
    def call_weights(self) -> dict[str, int]:
        """生成类调用的 calls 权重,如 {'image': 1, 'video': 5, ...}"""
        out: dict[str, int] = {}
        for pair in self.gen_call_weights.split(","):
            pair = pair.strip()
            if ":" in pair:
                name, _, val = pair.partition(":")
                try:
                    out[name.strip()] = int(val.strip())
                except ValueError:
                    continue
        return out

    @property
    def db_file(self) -> Path:
        return Path(self.db_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
