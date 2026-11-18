"""
경계 분류 학습용 라벨 생성 모듈 (A안: KLUE-RoBERTa 경계 분류).

data/synthetic/records.jsonl의 문서(text)를 문장 단위로 분리하고, 인접한 문장 쌍마다
"두 문장 사이가 청크 경계인지(label=1) 아닌지(label=0)"를 라벨링해서
src/models/train_boundary.py의 학습 입력으로 쓸 데이터를 만든다.

라벨은 data/gold/record_spans.jsonl의 sentences(문장 위치, visit_id, rx_ids, kind, flags)를 보고 결정하지만,
학습 입력으로 쓰이는 sentence_1/sentence_2 문장 자체에는 정답 JSON 값을 넣지 않는다
(정답을 입력에 섞으면 학습이 아니라 정답 누출이 되기 때문 - CLAUDE.md 규칙 확장).

라벨 규칙 (팀 동의, docs/project_context.md 7장·docs/schemas.md 5장과 같은 내용):
    record_spans.jsonl의 sentences에서 이웃한 두 문장(앞 A, 뒤 B)을 비교하고, 위에서부터 처음 맞는 규칙을 쓴다.
    1. B가 새 방문의 날짜 문장 → 1
    2. 같은 방문의 머리말(날짜·진단) 사이, 그리고 머리말과 그 방문의 첫 처방 문장 사이 → 0 (날짜가 처방과 떨어지지 않게. 표형의 "처방:" 줄도 머리말로 본다)
    3. A나 B가 한 문장 다중 처방(multi_rx_sentence)이거나 공통 속성 문장(shared_attribute)인 경계 → ambiguous
    4. A와 B의 rx_ids가 같음 → 0 (B가 prior_reference여도 0: 변경 이력 관계를 보존하기 위해)
    5. B가 prior_reference인데 A와 다른 처방을 가리킴 → ambiguous (현재 데이터에는 없음)
    6. 그 밖에 다른 처방 → 1
    - prior_reference flag는 라벨과 별개로 그대로 유지한다 (질문 hard 표시·오류 분석용).
    - ambiguous는 이진 분류 학습에서 제외하고, 최종 평가에서는 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.
    - 같은 방문의 두 번째 이후 청크에는 날짜 문장이 없다. 날짜 연결은 A2(날짜·약물 정보 추가)나 청크 메타데이터 머리말에서 다룬다.

A안은 2026-11-18에 확정됐다 (docs/project_context.md 2장). compute_ambiguous_ratio()는
파일럿에서 ambiguous 빈도를 재는 데 쓴다. 한 문장 다중 처방의 빈도·오류율이 크면
구절 단위 분할을 검토한다.
"""

from __future__ import annotations

from typing import Any


def split_sentences(document_text: str) -> list[tuple[str, int, int]]:
    """kiwipiepy로 문서를 문장 단위로 분리.

    입력: document_text (data/synthetic/의 렌더링된 문서 전체 텍스트)
    출력: [(문장 텍스트, start, end), ...] 형태의 리스트 (문자 오프셋 포함)

    주의: kiwipiepy의 기본 문장 분리는 "2026-09-03", "5mg", "1일 2회" 같은
    날짜/용량/횟수 표현 안의 마침표·숫자 경계에서 잘못 끊어낼 수 있다.
    TODO: 날짜(YYYY-MM-DD), 단위(mg, ml 등), 횟수 표현 패턴은 분리 대상에서
    제외하는 예외 처리를 추가해야 한다 (normalize.py의 정규화된 형식을 기준으로 판단).

    이 함수는 경계 라벨 생성과 추론(learned_chunker.py)이 같은 문장 분리를 쓰도록
    공용 함수로 옮길 예정이다 (gold 문장 경계와의 일치율도 그때 측정).
    """
    raise NotImplementedError  # TODO: kiwipiepy.Kiwi().split_into_sents() + 날짜/용량 예외 처리


def label_sentence_pair(sent1_info: dict[str, Any], sent2_info: dict[str, Any], patient: dict[str, Any]) -> str:
    """인접 문장 쌍에 대해 경계 라벨을 결정.

    입력:
        sent1_info, sent2_info: 문장별 메타데이터
            (문장이 어느 rx_id/visit_id/date에 속하는지, 공통 속성 설명 문장인지,
             이전 처방을 참조하는 문장인지, 한 문장에 여러 처방이 섞여 있는지 등.
             data/gold/record_spans.jsonl의 sentences에 있는 rx_ids, kind, flags로 판단.
             flags: shared_attribute / multi_rx_sentence / prior_reference, docs/schemas.md 1장)
        patient: data/gold/의 환자 dict (라벨 판단 근거로만 사용, 문장 내용에는 포함 안 함)
    출력: "0", "1", "ambiguous" 중 하나 (문서 상단의 라벨 규칙 참조)
    """
    raise NotImplementedError  # TODO: 같은 rx_id/날짜 여부, 공통 속성/참조/다중 처방 여부 판별


def build_sentence_pairs(document_text: str, document_id: str, patient_id: str, patient: dict[str, Any]) -> list[dict[str, Any]]:
    """문서 하나에서 인접 문장 쌍 샘플들을 생성.

    입력:
        document_text: 렌더링된 문서 전체 텍스트
        document_id, patient_id: 식별자
        patient: data/gold/의 환자 dict (라벨 판단에만 사용)
    출력:
        docs/schemas.md "경계 학습 샘플" 스키마를 따르는 dict 리스트
        ({"sample_id", "patient_id", "sentence_1", "sentence_2", "label"})
        label이 "ambiguous"인 샘플도 포함해서 반환 (분리 저장은 save_boundary_samples에서 처리)
    """
    raise NotImplementedError  # TODO: split_sentences() 결과를 순회하며 인접 쌍 + label_sentence_pair 호출


def save_boundary_samples(samples: list[dict[str, Any]], out_dir: str) -> None:
    """생성된 샘플을 학습용(label 0/1)과 ambiguous용으로 나눠서 data/interim/에 저장.

    입력: samples (build_sentence_pairs 결과, label에 "ambiguous" 포함 가능), out_dir
    출력: 없음
        - label이 "0" 또는 "1"인 샘플 -> {out_dir}/boundary_labels.jsonl (학습 입력)
        - label이 "ambiguous"인 샘플 -> {out_dir}/boundary_labels_ambiguous.jsonl (어려운 평가 집합)
    """
    raise NotImplementedError  # TODO: label 값으로 분기해서 각각 json 저장


def compute_ambiguous_ratio(samples: list[dict[str, Any]]) -> float:
    """전체 샘플 중 ambiguous 라벨 비율을 계산 (파일럿 빈도·오류율 측정, 구절 단위 분할 검토용).

    입력: samples (build_sentence_pairs 결과, label 0/1/ambiguous 섞여 있음)
    출력: ambiguous 샘플 수 / 전체 샘플 수 (0.0 ~ 1.0)
    """
    raise NotImplementedError  # TODO: label == "ambiguous" 개수를 len(samples)로 나눔
