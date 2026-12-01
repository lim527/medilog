"""
경계 분류 모델 학습 모듈 (A안).

KLUE-RoBERTa-base(configs/default.yaml의 boundary_model.backbone)를 파인튜닝해서,
인접한 두 문장 사이가 청크 경계인지 이진 분류하는 모델을 학습한다
(0 = 유지, 같은 청크 / 1 = 분리, 새 청크 시작). 학습된 체크포인트는
src/chunking/learned_chunker.py에서 로드해서 사용한다.

A안은 2026-11-18에 확정됐다 (docs/project_context.md 2장). 현재는 뼈대만 있다.

추론(learned_chunker.py)과 맞춰야 하는 약속:
    - 모델 입력은 src/models/boundary_inputs.py의 build_gap_inputs()로 만든다 (A0/A1/A2·Ablation 공용).
      틈 i의 입력 = (text_a, text_b), 라벨 = boundary_labels.jsonl의 같은 문장 쌍 라벨
    - AutoModelForSequenceClassification(num_labels=2, label 1 = 경계)로 학습하고,
      save_pretrained로 모델과 토크나이저를 {paths.boundary_models_dir}/{방법 이름}/ 에 함께 저장한다
      (예: results/boundary_models/learned_a2/. A3는 따로 학습하지 않고 learned_a2를 쓴다)
체크포인트(*.pt, *.bin, *.safetensors)는 .gitignore에 의해 커밋되지 않는다.
"""

from __future__ import annotations

from typing import Any


def build_boundary_labels(document_text: str, chunk_boundaries: list[int]) -> list[int]:
    """정답 경계 위치로부터 토큰 단위 레이블(0/1)을 생성.

    입력:
        document_text: 원본 문서 텍스트
        chunk_boundaries: 정답 경계의 문자 오프셋 리스트 (규칙 기반 결과나 사람이 라벨링한 경계)
    출력: 토큰 시퀀스 길이와 같은 0/1 레이블 리스트 (1 = 해당 토큰 뒤에서 경계)
    """
    raise NotImplementedError  # TODO: 토크나이저로 토큰화 후 경계 위치에 1 할당


def build_training_dataset(documents: list[str], boundaries_list: list[list[int]], tokenizer) -> Any:
    """여러 문서에 대해 학습용 데이터셋(토큰화 + 레이블)을 구성.

    입력: documents, boundaries_list (문서별 경계 리스트), tokenizer
    출력: 학습에 사용할 Dataset 객체 (input_ids, labels 등 포함)
    """
    raise NotImplementedError  # TODO: build_boundary_labels를 문서별로 호출 후 Dataset 구성


def train(config_path: str) -> str:
    """configs/default.yaml 설정으로 경계 분류 모델을 학습.

    입력: config_path (configs/default.yaml 경로)
    출력: 학습 완료 후 저장된 체크포인트 경로 (문자열)
    """
    raise NotImplementedError  # TODO: KLUE-RoBERTa 로드 -> fine-tuning -> 체크포인트 저장
