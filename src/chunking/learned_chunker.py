"""
학습 기반 청킹 (A안): KLUE-RoBERTa로 학습한 경계 분류 모델(models/train_boundary.py)을
사용해 문서를 분할하는 방법.

이번 주 규칙 기반(B안, rule_chunker.py) 결과를 보고 A안 도입 여부를 결정하기로 했으므로,
현재는 뼈대만 만들어 둔다. 모델 체크포인트는 .gitignore에 의해 커밋되지 않는다.
"""

from __future__ import annotations

from typing import Any


def load_boundary_model(checkpoint_path: str):
    """학습된 경계 분류 모델을 로드.

    입력: checkpoint_path (models/train_boundary.py가 저장한 체크포인트 경로)
    출력: 로드된 모델 객체 (추론에 사용)
    """
    raise NotImplementedError  # TODO: transformers로 체크포인트 로드


def predict_boundaries(model, document_text: str) -> list[int]:
    """문서 내에서 모델이 예측한 청크 경계(문자 오프셋) 목록을 반환.

    입력: model (load_boundary_model 결과), document_text
    출력: 경계로 판단된 문자 오프셋 리스트 (오름차순)
    """
    raise NotImplementedError  # TODO: 토큰 단위 경계 분류 결과를 문자 오프셋으로 변환


def chunk_document(document_text: str, document_id: str, patient_id: str, model) -> list[dict[str, Any]]:
    """예측된 경계를 기준으로 문서를 분할해 청크를 생성.

    입력: document_text, document_id, patient_id, model (로드된 경계 분류 모델)
    출력: docs/schemas.md "청크" 스키마를 따르는 dict 리스트
          (chunk_method는 "learned" 로 기록)
    """
    raise NotImplementedError  # TODO: predict_boundaries() 결과로 구간을 나눠 청크 생성
