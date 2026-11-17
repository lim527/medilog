"""
생성된 문서/청크의 길이(토큰 수, 문자 수) 통계를 분석하는 모듈.

청크 크기 후보(configs/default.yaml의 chunk_size_candidates: 64/128/256/512/1024)를
정할 때 참고하기 위해, 실제 문서 길이 분포와 처방 1건당 평균 토큰 수 등을 확인한다.
결과는 results/에 표/그림으로 저장한다.
"""

from __future__ import annotations

from typing import Any


def compute_document_length_stats(documents: list[str]) -> dict[str, float]:
    """문서들의 길이(문자 수, 토큰 수) 분포 통계를 계산.

    입력: 문서 텍스트 리스트
    출력: {"mean": ..., "median": ..., "min": ..., "max": ..., "p90": ...} 형태의 통계 dict
    """
    raise NotImplementedError  # TODO: 토크나이저로 토큰 수 계산 후 기술통계 산출


def compute_prescription_span_lengths(patients: list[dict[str, Any]], offsets_by_patient: dict[str, Any]) -> list[int]:
    """처방 1건이 문서 내에서 차지하는 글자 길이 목록을 계산.

    입력:
        patients: 환자 dict 리스트 (data/gold/)
        offsets_by_patient: data/gold/record_spans.jsonl의 spans (문서별, rx_id 하나에 span 여러 개 가능)
    출력: 각 처방(rx_id)의 (end - start) 길이를 모은 리스트
    """
    raise NotImplementedError  # TODO: offsets_by_patient 순회하며 길이 수집


def save_length_report(stats: dict[str, Any], out_path: str) -> None:
    """길이 통계 결과를 results/에 저장 (표 또는 그림).

    입력: stats (통계 dict), out_path (저장 경로)
    출력: 없음 (파일로 저장)
    """
    raise NotImplementedError  # TODO: csv 또는 png로 저장
