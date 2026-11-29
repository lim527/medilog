"""Gemini API 기반 LLM 답변 생성 모듈."""

from __future__ import annotations

import math
import os
import time
from typing import Any

from google import genai
from google.genai import errors, types


# 일시적인 오류에 대해서만 재시도한다.
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def validate_generation_config(
    config: dict[str, Any],
) -> None:
    """LLM 답변 생성 설정의 유효성을 검사한다."""

    if config.get("provider") != "gemini":
        raise ValueError("provider는 gemini여야 합니다.")

    model = config.get("model")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model은 비어 있지 않은 문자열이어야 합니다.")

    temperature = config.get("temperature")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature는 0 이상 2 이하이어야 합니다.")

    max_retries = config.get("max_retries")

    if (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
    ):
        raise ValueError("max_retries는 0 이상의 정수여야 합니다.")

    for name in (
        "initial_retry_delay_seconds",
        "max_retry_delay_seconds",
    ):
        value = config.get(name)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name}은 양수여야 합니다.")

    if (
        config["initial_retry_delay_seconds"]
        > config["max_retry_delay_seconds"]
    ):
        raise ValueError("최초 재시도 대기 시간이 상한을 초과합니다.")


def extract_usage(response: Any) -> dict[str, int | None]:
    """Gemini 응답에서 실제 API 토큰 사용량을 추출한다."""

    usage = getattr(response, "usage_metadata", None)

    fields = (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
        "total_token_count",
    )

    return {
        field: getattr(usage, field, None)
        for field in fields
    }


class GeminiClient:
    """기존 generate_answer의 llm_fn으로 사용할 Gemini 호출 객체."""

    def __init__(
        self,
        config: dict[str, Any],
        client: Any = None,
    ) -> None:
        validate_generation_config(config)

        self.model = config["model"]
        self.temperature = config["temperature"]
        self.max_retries = config["max_retries"]
        self.initial_retry_delay = config[
            "initial_retry_delay_seconds"
        ]
        self.max_retry_delay = config[
            "max_retry_delay_seconds"
        ]

        # 테스트에서는 가짜 API 클라이언트를 전달할 수 있다.
        if client is not None:
            self.client = client
        else:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()

            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY 환경변수가 설정되지 않았습니다."
                )

            # SDK 자체 재시도를 제한하여 중복 재시도를 방지한다.
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(
                        attempts=1
                    )
                ),
            )

        self.last_usage: dict[str, int | None] | None = None
        self.last_attempt_count = 0
        self.last_elapsed_seconds: float | None = None

    def __call__(self, prompt: str) -> str:
        """프롬프트를 전달하고 유효한 답변 문자열을 반환한다."""

        # 이전 요청의 사용량이 남지 않도록 초기화한다.
        self.last_usage = None
        self.last_attempt_count = 0
        self.last_elapsed_seconds = None

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("프롬프트는 비어 있지 않아야 합니다.")

        start_time = time.perf_counter()
        delay = self.initial_retry_delay

        try:
            for attempt in range(self.max_retries + 1):
                self.last_attempt_count = attempt + 1

                try:
                    response = self.client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=self.temperature,
                        ),
                    )

                except errors.APIError as exc:
                    status_code = getattr(exc, "code", None)

                    # 권한 오류, 모델 오류 등은 재시도하지 않는다.
                    if status_code not in RETRYABLE_STATUS_CODES:
                        raise

                    # 허용된 재시도 횟수를 모두 사용한 경우 종료한다.
                    if attempt >= self.max_retries:
                        raise

                    print(
                        f"Gemini API 오류({status_code}): "
                        f"{delay}초 후 재시도 "
                        f"({attempt + 1}/{self.max_retries})"
                    )

                    time.sleep(delay)

                    delay = min(
                        delay * 2,
                        self.max_retry_delay,
                    )

                    continue

                self.last_usage = extract_usage(response)

                answer = response.text

                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError(
                        "Gemini가 유효한 답변을 반환하지 않았습니다."
                    )

                return answer.strip()

            raise RuntimeError("Gemini 답변 생성에 실패했습니다.")

        finally:
            self.last_elapsed_seconds = (
                time.perf_counter() - start_time
            )
