"""
동일 토큰 예산 기반 청크 선택 모듈.

유사도 순으로 정렬된 검색 결과에서 토큰 예산을 초과하지 않는
연속된 상위 청크를 선택한다.

원본 청크의 텍스트, 경계, 메타데이터 및 검색 순위를 변경하지 않는다.
"""

from __future__ import annotations

from typing import Any


def select_chunks_within_budget(
    ranked_chunks: list[dict[str, Any]],
    token_budget: int,
    policy: str = "prefix",
) -> list[dict[str, Any]]:
    """토큰 예산 내에서 검색 순위를 유지하며 청크를 선택한다.

    입력:
        ranked_chunks: 유사도 내림차순으로 정렬된 청크 리스트
        token_budget: 허용되는 최대 토큰 수
        policy: 청크 선택 정책 (현재 prefix만 지원)

    출력:
        토큰 예산을 초과하지 않는 연속된 상위 청크 리스트

    주의:
        청크의 token_count는 공통 토크나이저 기준이다.
        첫 번째 청크가 예산을 초과하면 빈 리스트를 반환한다.
        입력 청크의 내용과 순서는 변경하지 않는다.
    """

    # 토큰 예산은 양의 정수여야 한다.
    if (
        not isinstance(token_budget, int)
        or isinstance(token_budget, bool)
        or token_budget <= 0
    ):
        raise ValueError(
            "token_budget은 1 이상의 정수여야 합니다."
        )

    # 현재는 검색 순위를 유지하는 prefix 정책만 지원한다.
    if policy != "prefix":
        raise ValueError(
            "현재 지원하는 토큰 예산 정책은 prefix입니다."
        )

    # 전체 입력 청크의 토큰 수와 ID를 검증한다.
    seen_ids = set()

    for chunk in ranked_chunks:

        chunk_id = chunk.get("chunk_id")
        token_count = chunk.get("token_count")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                "유효하지 않은 chunk_id입니다."
            )

        if chunk_id in seen_ids:
            raise ValueError(
                f"중복된 청크 ID입니다: {chunk_id}"
            )

        seen_ids.add(chunk_id)

        if (
            not isinstance(token_count, int)
            or isinstance(token_count, bool)
            or token_count <= 0
        ):
            raise ValueError(
                f"유효하지 않은 token_count입니다: {chunk_id}"
            )

    # 검색 순위대로 토큰 수를 누적한다.
    selected_chunks = []
    used_tokens = 0

    for chunk in ranked_chunks:

        token_count = chunk["token_count"]

        # 다음 청크가 예산을 초과하면 검색 결과 선택을 종료한다.
        if used_tokens + token_count > token_budget:
            break

        selected_chunks.append(chunk)
        used_tokens += token_count

    return selected_chunks