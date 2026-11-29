
"""Gemini API 호출 모듈 단위 테스트."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import errors

from src.retrieval.gemini_client import (
    GeminiClient,
    extract_usage,
    validate_generation_config,
)
from src.retrieval.generate_answer import generate_answer


@pytest.fixture
def generation_config():
    """테스트용 LLM 설정."""
    return {
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "temperature": 0,
        "max_retries": 5,
        "initial_retry_delay_seconds": 2,
        "max_retry_delay_seconds": 60,
    }


@pytest.fixture
def fake_response():
    """실제 API를 호출하지 않는 가짜 Gemini 응답."""
    return SimpleNamespace(
        text="  10mg  ",
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=3,
            thoughts_token_count=None,
            cached_content_token_count=None,
            total_token_count=123,
        ),
    )


def make_api_error(code):
    """테스트용 Gemini API 오류를 생성한다."""
    error_class = (
        errors.ServerError if code >= 500
        else errors.ClientError
    )

    return error_class(
        code,
        {
            "error": {
                "code": code,
                "message": "테스트 오류",
                "status": "TEST_ERROR",
            }
        },
    )


def test_valid_config(generation_config):
    original = deepcopy(generation_config)

    validate_generation_config(generation_config)

    assert generation_config == original


@pytest.mark.parametrize(
    "key,value",
    [
        ("provider", "unknown"),
        ("model", ""),
        ("model", None),
        ("temperature", -1),
        ("temperature", 3),
        ("temperature", True),
        ("temperature", float("nan")),
        ("max_retries", -1),
        ("max_retries", 1.5),
        ("max_retries", True),
        ("initial_retry_delay_seconds", 0),
        ("initial_retry_delay_seconds", 61),
        ("max_retry_delay_seconds", -1),
        ("max_retry_delay_seconds", float("inf")),
    ],
)
def test_invalid_config(generation_config, key, value):
    generation_config[key] = value

    with pytest.raises(ValueError):
        validate_generation_config(generation_config)


def test_missing_api_key(generation_config, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient(generation_config)


def test_sdk_initialization(generation_config, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    constructor = Mock()

    monkeypatch.setattr(
        "src.retrieval.gemini_client.genai.Client",
        constructor,
    )

    GeminiClient(generation_config)

    constructor.assert_called_once()

    kwargs = constructor.call_args.kwargs

    assert kwargs["api_key"] == "fake-test-key"
    assert kwargs["http_options"].retry_options.attempts == 1


def test_successful_generation(
    generation_config,
    fake_response,
):
    api = Mock()
    api.models.generate_content.return_value = fake_response

    client = GeminiClient(generation_config, client=api)

    answer = client("테스트 프롬프트")

    assert answer == "10mg"
    assert client.last_attempt_count == 1
    assert client.last_elapsed_seconds >= 0

    assert client.last_usage == {
        "prompt_token_count": 120,
        "candidates_token_count": 3,
        "thoughts_token_count": None,
        "cached_content_token_count": None,
        "total_token_count": 123,
    }

    api.models.generate_content.assert_called_once()

    kwargs = api.models.generate_content.call_args.kwargs

    assert kwargs["model"] == generation_config["model"]
    assert kwargs["contents"] == "테스트 프롬프트"
    assert kwargs["config"].temperature == 0
    assert kwargs["config"].tools is None


@pytest.mark.parametrize("prompt", ["", " ", None, 123])
def test_invalid_prompt(generation_config, prompt):
    api = Mock()
    client = GeminiClient(generation_config, client=api)

    with pytest.raises(ValueError):
        client(prompt)

    api.models.generate_content.assert_not_called()


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_retryable_errors(
    generation_config,
    fake_response,
    monkeypatch,
    code,
):
    api = Mock()

    api.models.generate_content.side_effect = [
        make_api_error(code),
        fake_response,
    ]

    sleep = Mock()

    monkeypatch.setattr(
        "src.retrieval.gemini_client.time.sleep",
        sleep,
    )

    client = GeminiClient(generation_config, client=api)

    assert client("테스트") == "10mg"
    assert client.last_attempt_count == 2
    assert api.models.generate_content.call_count == 2

    sleep.assert_called_once_with(2)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_non_retryable_errors(
    generation_config,
    monkeypatch,
    code,
):
    api = Mock()
    api.models.generate_content.side_effect = make_api_error(code)

    sleep = Mock()

    monkeypatch.setattr(
        "src.retrieval.gemini_client.time.sleep",
        sleep,
    )

    client = GeminiClient(generation_config, client=api)

    with pytest.raises(errors.APIError):
        client("테스트")

    assert client.last_attempt_count == 1
    assert client.last_usage is None
    assert client.last_elapsed_seconds >= 0

    api.models.generate_content.assert_called_once()
    sleep.assert_not_called()


def test_retry_exhaustion(generation_config, monkeypatch):
    api = Mock()
    api.models.generate_content.side_effect = make_api_error(503)

    delays = []

    monkeypatch.setattr(
        "src.retrieval.gemini_client.time.sleep",
        delays.append,
    )

    client = GeminiClient(generation_config, client=api)

    with pytest.raises(errors.APIError):
        client("테스트")

    assert api.models.generate_content.call_count == 6
    assert client.last_attempt_count == 6
    assert delays == [2, 4, 8, 16, 32]
    assert client.last_usage is None


def test_retry_delay_cap(
    generation_config,
    fake_response,
    monkeypatch,
):
    generation_config["max_retry_delay_seconds"] = 5

    api = Mock()

    api.models.generate_content.side_effect = [
        make_api_error(503),
        make_api_error(503),
        make_api_error(503),
        make_api_error(503),
        fake_response,
    ]

    delays = []

    monkeypatch.setattr(
        "src.retrieval.gemini_client.time.sleep",
        delays.append,
    )

    client = GeminiClient(generation_config, client=api)

    assert client("테스트") == "10mg"
    assert delays == [2, 4, 5, 5]


def test_zero_retries(generation_config, monkeypatch):
    generation_config["max_retries"] = 0

    api = Mock()
    api.models.generate_content.side_effect = make_api_error(503)

    sleep = Mock()

    monkeypatch.setattr(
        "src.retrieval.gemini_client.time.sleep",
        sleep,
    )

    client = GeminiClient(generation_config, client=api)

    with pytest.raises(errors.APIError):
        client("테스트")

    assert client.last_attempt_count == 1
    api.models.generate_content.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("text", ["", " ", None])
def test_empty_response(
    generation_config,
    fake_response,
    text,
):
    fake_response.text = text

    api = Mock()
    api.models.generate_content.return_value = fake_response

    client = GeminiClient(generation_config, client=api)

    with pytest.raises(ValueError):
        client("테스트")

    api.models.generate_content.assert_called_once()


def test_missing_usage():
    response = SimpleNamespace(text="10mg")

    usage = extract_usage(response)

    assert len(usage) == 5
    assert all(value is None for value in usage.values())


def test_usage_reset(
    generation_config,
    fake_response,
):
    api = Mock()

    api.models.generate_content.side_effect = [
        fake_response,
        make_api_error(403),
    ]

    client = GeminiClient(generation_config, client=api)

    assert client("첫 번째 질문") == "10mg"
    assert client.last_usage["total_token_count"] == 123

    with pytest.raises(errors.APIError):
        client("두 번째 질문")

    assert client.last_usage is None
    assert client.last_attempt_count == 1


def test_generate_answer_integration(
    generation_config,
    fake_response,
):
    api = Mock()
    api.models.generate_content.return_value = fake_response

    client = GeminiClient(generation_config, client=api)

    chunks = [
        {
            "chunk_id": "test-chunk-1",
            "text": "아토르바스타틴 10mg을 복용한다.",
        }
    ]

    result = generate_answer(
        question="현재 아토르바스타틴 용량은?",
        retrieved_chunks=chunks,
        llm_fn=client,
        mode="evaluation",
    )

    assert result["answer"] == "10mg"
    assert result["used_chunk_ids"] == ["test-chunk-1"]

    prompt = api.models.generate_content.call_args.kwargs[
        "contents"
    ]

    assert "아토르바스타틴 10mg을 복용한다." in prompt
    assert "현재 아토르바스타틴 용량은?" in prompt
    assert "test-chunk-1" in prompt


def test_empty_retrieval_skips_api(generation_config):
    api = Mock()
    client = GeminiClient(generation_config, client=api)

    result = generate_answer(
        question="현재 복용량은?",
        retrieved_chunks=[],
        llm_fn=client,
        mode="evaluation",
    )

    assert result["answer"] == "확인할 수 없습니다"
    assert result["used_chunk_ids"] == []
    assert client.last_attempt_count == 0

    api.models.generate_content.assert_not_called()
