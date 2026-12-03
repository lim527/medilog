"""
A안 경계 분류 모델의 입력 만들기 (학습·추론 공용).

경계 모델 학습(src/models/train_boundary.py)과 추론(src/chunking/learned_chunker.py)이
모두 이 모듈의 build_gap_inputs() 하나만 쓴다. 학습 때 본 입력과 추론 때 넣는 입력의 모양이
조금이라도 다르면 모델 성능이 떨어지기 때문이다.

입력은 원문(records.jsonl의 text)과 공통 문장 분리 결과(src/chunking/sentence_splitter.py)뿐이다.
정답 파일(data/gold/)의 처방 ID·속성은 절대 넣지 않는다 (docs/project_context.md 2장).

"틈(gap)" i = 문장 i와 문장 i+1 사이. 문장이 n개면 틈은 n-1개이고, 모델은 틈마다 경계 확률을 낸다.
경계 라벨(make_boundary_labels.py)의 sentence_1/sentence_2 순서와 같다.

버전별 입력 (docs/project_context.md 2장, 청킹 계획서 6.5절):
    - A0: (앞 문장, 뒤 문장) 두 문장만
    - A1: 앞쪽에 앞 문맥 문장, 뒤쪽에 뒤 문맥 문장을 붙인다 (context_sentences개씩)
          text_a = 앞 문맥 ... + 앞 문장 / text_b = 뒤 문장 + 뒤 문맥 ...
          → 틈은 항상 text_a 끝과 text_b 시작 사이에 있다
    - A2: A1 + 원문에서 뽑은 날짜·약물 정보를 각 쪽 앞에 붙인다
          "[날짜 2026-05-15] [약물 암로디핀, 로사르탄] " 형식
          · 앞 날짜: 앞 문장까지 나온 마지막 진료 날짜 문장의 날짜 (현재 방문 날짜)
          · 뒤 날짜: 뒤 문장이 날짜 문장이면 그 날짜, 아니면 앞 날짜와 같음
          · 약물: 앞 문장 / 뒤 문장에 나오는 약물명 (configs/drug_list.csv 사전)
          · 정보가 없으면 "없음"으로 쓴다 (입력 모양을 일정하게 유지)
    - A3: 새 모델이 아니라 기반 모델(A3_BASE) + 추론 설정(임계값·최대 청크 크기) 최적화 → 입력은 기반 모델과 같다
          팀 결정(2026-12-02): A1·A2는 보류하고 A3는 A0 기반으로 진행 → A3_BASE = "a0"
    - Ablation: learned_a2_no_context / learned_a2_no_date / learned_a2_no_drug 처럼
      "_no_{요소}"를 붙이면 그 요소만 뺀다 (configs/default.yaml chunking.learned_variants 주석)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.chunking.fixed_chunker import extract_dates
from src.chunking.simple_rule_chunker import find_drugs, is_date_sentence

LEARNED_PREFIX = "learned_"

# 날짜·약물 정보가 없을 때 쓰는 값
EMPTY_INFO = "없음"


@dataclass(frozen=True)
class InputFeatures:
    """경계 모델 입력에 무엇을 넣는지."""

    use_context: bool = False   # 앞뒤 문맥 문장 (A1부터)
    use_date: bool = False      # 날짜 정보 (A2부터)
    use_drug: bool = False      # 약물 정보 (A2부터)


# 학습 버전별 입력 구성
BASE_FEATURES = {
    "a0": InputFeatures(),
    "a1": InputFeatures(use_context=True),
    "a2": InputFeatures(use_context=True, use_date=True, use_drug=True),
}

# A3가 쓰는 학습 모델 버전 (팀 결정 2026-12-02: A0 기반. A2를 재개하면 "a2"로 바꾼다)
A3_BASE = "a0"

# Ablation 접미사 → 끄는 요소
ABLATION_FIELDS = {"context": "use_context", "date": "use_date", "drug": "use_drug"}


@dataclass(frozen=True)
class LearnedVariant:
    """청킹 방법 이름(learned_*)을 해석한 결과."""

    method: str             # 청킹 방법 이름 그대로 (예: learned_a3, learned_a2_no_date)
    model_name: str         # 체크포인트 폴더 이름 = 학습한 모델 이름 (A3는 A3_BASE 모델, 현재 learned_a0)
    features: InputFeatures
    tuned_inference: bool   # True면 A3: Validation에서 고른 임계값·최대 청크 크기를 쓴다


def parse_variant(method: str) -> LearnedVariant:
    """청킹 방법 이름 → 학습 모델 이름·입력 구성·A3 여부.

    예:
        learned_a0          → 모델 learned_a0, 두 문장만
        learned_a3          → 모델 learned_a0, A0 입력, 튜닝된 추론 설정 (A3_BASE = "a0")
        learned_a2_no_date  → 모델 learned_a2_no_date, A2 입력에서 날짜만 뺌
    """
    if not method.startswith(LEARNED_PREFIX):
        raise ValueError(f"학습 기반 청킹 방법 이름이 아닙니다: {method}")

    version, *ablations = method.removeprefix(LEARNED_PREFIX).split("_no_")

    tuned = version == "a3"
    base = A3_BASE if tuned else version
    if base not in BASE_FEATURES:
        raise ValueError(f"알 수 없는 A안 버전입니다: {method} (가능: a0, a1, a2, a3)")

    features = BASE_FEATURES[base]
    for name in ablations:
        if name not in ABLATION_FIELDS:
            raise ValueError(f"알 수 없는 Ablation 요소입니다: {method} (가능: {', '.join(ABLATION_FIELDS)})")
        features = replace(features, **{ABLATION_FIELDS[name]: False})

    # A3 Ablation은 기반 모델의 Ablation 모델을 쓴다 (예: A3_BASE가 a2면 learned_a3_no_date → learned_a2_no_date)
    model_name = LEARNED_PREFIX + "_no_".join([base, *ablations])
    return LearnedVariant(method=method, model_name=model_name, features=features, tuned_inference=tuned)


def _sentence_dates(sentences: list[str]) -> list[str | None]:
    """문장마다 '그 문장까지의 현재 방문 날짜' (날짜 문장이 나오면 바뀐다)."""
    current: str | None = None
    result = []
    for sentence in sentences:
        if is_date_sentence(sentence):
            dates = extract_dates(sentence)
            if dates:
                current = dates[0]
        result.append(current)
    return result


def _info_prefix(date: str | None, drugs: list[str], features: InputFeatures) -> str:
    parts = []
    if features.use_date:
        parts.append(f"[날짜 {date or EMPTY_INFO}]")
    if features.use_drug:
        parts.append(f"[약물 {', '.join(drugs) if drugs else EMPTY_INFO}]")
    return " ".join(parts) + " " if parts else ""


def encode_pairs(tokenizer, pairs, max_length: int):
    """(text_a, text_b) 쌍 목록 → 모델 입력 텐서 (학습·추론 공용).

    klue/roberta-base 토크나이저는 문장 쌍의 두 번째 문장에 token_type_ids=1을 주지만
    모델은 type_vocab_size=1이라 1번 임베딩이 없다 → token_type_ids를 넘기지 않는다.
    """
    return tokenizer(
        [a for a, _ in pairs], [b for _, b in pairs],
        truncation=True, max_length=max_length, padding=True,
        return_tensors="pt", return_token_type_ids=False,
    )


def build_gap_inputs(
    sentences: list[str],
    features: InputFeatures,
    context_sentences: int = 2,
) -> list[tuple[str, str]]:
    """문장 목록 → 틈마다 (text_a, text_b) 입력 쌍 (틈 수 = 문장 수 - 1).

    입력:
        sentences: 공통 문장 분리 결과 문장 텍스트 (원문 그대로, 문서 순서)
        features: 입력 구성 (parse_variant(...).features)
        context_sentences: A1/A2에서 앞뒤로 붙이는 문맥 문장 수
    출력: [(text_a, text_b), ...]
    """
    if context_sentences < 0:
        raise ValueError("context_sentences는 0 이상이어야 합니다.")

    n = len(sentences)
    if n < 2:
        return []

    dates = _sentence_dates(sentences) if features.use_date else [None] * n
    drugs = [find_drugs(s) for s in sentences] if features.use_drug else [[] for _ in sentences]
    width = context_sentences if features.use_context else 0

    pairs = []
    for i in range(n - 1):
        left = " ".join(sentences[max(0, i - width): i + 1])
        right = " ".join(sentences[i + 1: i + 2 + width])

        # 뒤 문장이 날짜 문장이 아니면 _sentence_dates가 앞 날짜를 그대로 이어 준다
        text_a = _info_prefix(dates[i], drugs[i], features) + left
        text_b = _info_prefix(dates[i + 1], drugs[i + 1], features) + right
        pairs.append((text_a, text_b))
    return pairs
