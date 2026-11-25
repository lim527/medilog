"""
공통 문장 분리 모듈 (A안 경계 라벨 생성·학습·추론 공용).

경계 라벨 생성(src/preprocess/make_boundary_labels.py), 경계 모델 학습(src/models/train_boundary.py),
추론(src/chunking/learned_chunker.py)이 모두 이 모듈의 split_sentences() 하나만 쓴다.
같은 문장 분리를 써야 학습 때 본 문장 쌍과 추론 때 만나는 문장 쌍의 모양이 같아진다.

입력은 원문 문자열(data/synthetic/records.jsonl의 text)뿐이다. 정답 파일(data/gold/)은 읽지 않는다.
gold 문장 경계와의 일치율은 src/evaluation/evaluate_sentence_split.py에서 따로 잰다.

분리 방법 (backend):
    - "rule" (기본값): 줄바꿈으로 먼저 나누고, 한 줄 안에서는 문장 끝 부호(. ! ?) 뒤에 공백이 오거나
      줄이 끝나는 곳에서 나눈다.
        · 소수점(0.6mg, 12.5mg, 6.25mg): 마침표 뒤에 공백이 없으므로 나뉘지 않는다.
        · 날짜(2026.09.03): 마찬가지로 나뉘지 않는다.
        · "2026. 9. 3."처럼 마침표 뒤에 공백이 있는 숫자 날짜: 마침표 앞뒤가 모두 숫자면 나누지 않는다.
        · 표형 문서: 한 줄(진료일·진단·처방:·처방 항목)이 한 문장이 된다.
    - "kiwi": 줄바꿈으로 먼저 나누고, 한 줄 안에서는 kiwipiepy의 split_into_sents()를 쓴다 (비교용).

출력 문장 위치는 앞뒤 공백을 뺀 원문 문자 오프셋 [start, end)이다. 원문은 바꾸지 않는다.
"""

from __future__ import annotations

import re
from functools import lru_cache

DEFAULT_BACKEND = "rule"
BACKENDS = ("rule", "kiwi")

# 문장 끝 부호: . ! ? 뒤에 공백이 오거나 줄 끝
_SENT_END = re.compile(r"[.!?](?=\s|$)")
# 마침표 바로 앞이 "YYYY. M. D" 모양인 숫자 날짜
_DATE_BEFORE_DOT = re.compile(r"(?<!\d)\d{4}\.\s*\d{1,2}\.\s*\d{1,2}$")


def _line_spans(text: str) -> list[tuple[int, int]]:
    """줄바꿈 기준으로 나눈 줄의 [start, end) 목록 (빈 줄은 뺀다)."""
    spans = []
    pos = 0
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        if line.strip():
            spans.append((start, end))
        pos = end + 1  # "\n" 한 글자
    return spans


def _strip_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """[start, end)의 앞뒤 공백을 뺀 위치. 공백뿐이면 None."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _is_numeric_date_dot(text: str, dot: int, line_end: int, line_start: int = 0) -> bool:
    """"2026. 9. 3."처럼 숫자 날짜 안의 마침표인지.

    - 마침표 앞이 숫자이고, 공백 뒤 다음 글자도 숫자 → 날짜 중간 ("2026. 9.")
    - 마침표 바로 앞이 "YYYY. M. D" 모양 → 날짜를 닫는 마침표 ("2026. 9. 3. 내과 진료.")
    """
    if dot == 0 or not text[dot - 1].isdigit():
        return False
    if _DATE_BEFORE_DOT.search(text, line_start, dot):
        return True
    j = dot + 1
    while j < line_end and text[j] == " ":
        j += 1
    return j < line_end and text[j].isdigit()


def _split_line_rule(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    cur = start
    for m in _SENT_END.finditer(text, start, end):
        dot = m.start()
        if _is_numeric_date_dot(text, dot, end, start):
            continue
        piece = _strip_span(text, cur, dot + 1)
        if piece:
            spans.append(piece)
        cur = dot + 1
    piece = _strip_span(text, cur, end)
    if piece:
        spans.append(piece)
    return spans


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def _split_line_kiwi(text: str, start: int, end: int) -> list[tuple[int, int]]:
    line = text[start:end]
    spans = []
    for sent in _kiwi().split_into_sents(line):
        piece = _strip_span(text, start + sent.start, start + sent.end)
        if piece:
            spans.append(piece)
    return spans


def split_sentence_spans(document_text: str, backend: str = DEFAULT_BACKEND) -> list[tuple[int, int]]:
    """원문 → 문장 위치 [(start, end), ...] (원문 문자 오프셋, 앞뒤 공백 제외, 위치 순서).

    입력:
        document_text: records.jsonl의 text (원문 그대로)
        backend: "rule"(기본) 또는 "kiwi"
    출력: [(start, end), ...]
    """
    if backend not in BACKENDS:
        raise ValueError(f"알 수 없는 문장 분리 방법: {backend} (가능: {BACKENDS})")
    split_line = _split_line_rule if backend == "rule" else _split_line_kiwi
    spans: list[tuple[int, int]] = []
    for line_start, line_end in _line_spans(document_text):
        spans.extend(split_line(document_text, line_start, line_end))
    return spans


def split_sentences(document_text: str, backend: str = DEFAULT_BACKEND) -> list[tuple[str, int, int]]:
    """원문 → [(문장 텍스트, start, end), ...]. 문장 텍스트는 document_text[start:end] 그대로다."""
    return [(document_text[s:e], s, e) for s, e in split_sentence_spans(document_text, backend)]
