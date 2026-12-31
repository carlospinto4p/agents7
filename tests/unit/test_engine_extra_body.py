"""Unit tests for the engine's `extra_body`.

The fields go in the body of every request to an OpenAI-compatible
server, for what only one of them has, such as DeepSeek's switch for
thinking. The requests here go to a transport that records them, so what
is checked is what the server would read.
"""

import json

import httpx
import openai
import pytest

from agents7.agents.config_loader import build_engine
from agents7.exceptions import AgentConfigurationError
from agents7.llm.base import LLMEngine
from agents7.llm.cache import CacheConfig

NO_THINKING = {"thinking": {"type": "disabled"}}
MESSAGES = [{"role": "user", "content": "hi"}]


def _answer(request: httpx.Request, stream: bool) -> httpx.Response:
    if stream:
        chunk = {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hey"}}],
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )
    return httpx.Response(
        200,
        json={
            "id": "1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hey"},
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        },
    )


def _record(provider) -> list[dict]:
    """Answer *provider*'s requests here, and return their bodies."""
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _answer(request, bodies[-1]["stream"])

    transport = httpx.MockTransport(answer)
    common = {"base_url": "http://test", "api_key": "x", "max_retries": 0}
    provider._client = openai.OpenAI(
        http_client=httpx.Client(transport=transport), **common
    )
    provider._async_client = openai.AsyncOpenAI(
        http_client=httpx.AsyncClient(transport=transport), **common
    )
    return bodies


def _engine(**kwargs) -> LLMEngine:
    return LLMEngine("openai_compat", "m", api_key="x", **kwargs)


def test_extra_body_is_in_the_request():
    engine = _engine(extra_body=NO_THINKING)
    bodies = _record(engine.llm_provider)
    engine.chat(MESSAGES)
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert bodies[0]["model"] == "m"


async def test_extra_body_is_in_the_async_request():
    engine = _engine(extra_body=NO_THINKING)
    bodies = _record(engine.llm_provider)
    await engine.chat_async(MESSAGES)
    assert bodies[0]["thinking"] == {"type": "disabled"}


def test_extra_body_is_in_the_streamed_request():
    engine = _engine(extra_body=NO_THINKING)
    bodies = _record(engine.llm_provider)
    list(engine.chat_stream(MESSAGES))
    assert bodies[0]["thinking"] == {"type": "disabled"}


def test_extra_body_stays_when_the_schema_is_refused():
    """A request in plain JSON, after a refusal, has the fields too."""
    engine = _engine(extra_body=NO_THINKING)
    engine.llm_provider._schema_unsupported = True
    bodies = _record(engine.llm_provider)
    engine.chat(MESSAGES, output_format={"type": "object"})
    assert bodies[0]["response_format"] == {"type": "json_object"}
    assert bodies[0]["thinking"] == {"type": "disabled"}


def test_nothing_is_added_without_extra_body():
    engine = _engine()
    bodies = _record(engine.llm_provider)
    engine.chat(MESSAGES)
    assert set(bodies[0]) == {"model", "messages", "temperature", "stream"}


def test_a_fallback_model_gets_the_same_extra_body():
    engine = _engine(extra_body=NO_THINKING, fallback_model="m2")
    assert engine._fallback_provider._extra_body == NO_THINKING


def test_a_fallback_engine_has_its_own_extra_body():
    engine = build_engine(
        {
            "provider": "openai_compat",
            "model": "m",
            "api_key": "x",
            "extra_body": NO_THINKING,
            "fallback_engine": {
                "provider": "openai_compat",
                "model": "m2",
                "api_key": "x",
            },
        }
    )
    assert engine.extra_body == NO_THINKING
    assert engine.fallback_engine.extra_body is None


def test_a_cached_reply_is_not_used_for_another_extra_body(tmp_path):
    """Turning thinking off does not serve what it wrote with it on."""
    cache = CacheConfig(backend="sqlite", path=str(tmp_path / "cache.db"))
    before = _engine(cache=cache)
    _record(before.llm_provider)
    before.chat(MESSAGES, temperature=0)
    after = _engine(cache=cache, extra_body=NO_THINKING)
    bodies = _record(after.llm_provider)
    after.chat(MESSAGES, temperature=0)
    after.chat(MESSAGES, temperature=0)
    assert len(bodies) == 1


@pytest.mark.parametrize("provider", ["ollama", "anthropic"])
def test_a_provider_that_cannot_send_it_refuses_it(provider):
    with pytest.raises(ValueError, match="extra_body"):
        LLMEngine(provider, "m", extra_body=NO_THINKING)


@pytest.mark.parametrize("bad", ["thinking", ["thinking"], True])
def test_a_config_refuses_an_extra_body_that_is_not_a_mapping(bad):
    with pytest.raises(AgentConfigurationError, match="extra_body"):
        build_engine(
            {"provider": "openai_compat", "model": "m", "extra_body": bad}
        )
