"""
날짜 포함 규칙 청킹 (R0 + 방문 날짜 연결): R0 처방 청크마다 그 방문의 진료 날짜 문장을 붙인다.

배경 (docs/project_context.md 7장, 2026-11-27):
    R0(simple_rule_chunker.py)는 처방 1건 = 청크 1개라 날짜 문장이 처방과 다른 청크(머리말)로 분리된다.
    그래서 Top-K에 날짜 청크가 함께 검색되지 않으면 관계 완전성이 0이 된다.
    이 방법은 R0의 처방 단위는 그대로 두고 날짜만 처방 옆에 붙여서, 날짜 분리의 영향만 따로 확인한다.
    (팀 결정 2026-12-03: 모든 처방 청크에 날짜를 붙이는 방식. 첫 처방에만 붙이면 처방마다 날짜 정보가 달라져 일관성이 없음)

청킹 규칙:
    1. 문장 묶기는 R0의 group_sentences()를 그대로 쓴다 (날짜 문장에서 새 방문, 약물명 기준으로 처방 묶기)
    2. 처방 청크마다 "그 앞에서 가장 최근에 나온 날짜 문장"(= 현재 방문의 진료일 문장)을 붙인다
       - 청크 text = 날짜 문장 + "\\n" + 처방 구간 (둘 다 원문 그대로, 원문 수정 없음)
       - source_spans = [날짜 문장 구간, 처방 구간] (검색 평가는 source_spans로 근거 포함 여부를 판단한다)
       - 문서 앞에 날짜 문장이 아직 없으면 붙이지 않는다 (R0 청크와 같음)
    3. 머리말 청크(날짜·진단)는 R0처럼 따로 둔다 → 모든 문장이 자기 청크 하나를 가진다
    4. 날짜 문장이 아닌 문장에 날짜 표현이 있으면(문장 중간의 날짜), 그 묶음부터 다음 날짜 문장까지는
       날짜를 붙이지 않는다. 새 방문일 수 있는데 R0는 이를 방문 시작으로 못 알아보므로,
       이전 방문 날짜를 붙이면 R0에 없던 잘못된 관계가 생기기 때문이다 (#20 리뷰)
    5. 날짜로 시작하는 문장이라도 과거 진료 참조이면 방문 날짜로 쓰지 않고, 다음 날짜 문장까지 날짜를 붙이지 않는다
       (예: "2026-01-01에 이전 진료를 받았다."). R0 묶음·경계는 그대로 둔다 (#20 2차 리뷰)
       - 과거 참조: 직전 방문 날짜보다 늦지 않은 날짜(기록은 방문 날짜 순서), 또는 "이전"·"지난"·"과거" 표현이 있는 문장

start / end:
    처방 청크의 start/end는 R0와 같은 처방 구간이다 (붙인 날짜 문장은 포함하지 않음).
    경계 평가(evaluate_chunk_boundaries.py)는 start/end로 "문장이 어느 청크에 있는지"를 보므로
    경계 F1·처방 보존율은 R0와 같게 나온다 (청크를 나누는 방식은 바꾸지 않았다는 뜻).
    날짜 연결의 효과는 검색 평가(관계 완전성)에서 나타난다.
    주의: text가 document_text[start:end]와 같지 않다. 원문 구간은 source_spans를 본다.

한계 (R0와 같음):
    날짜가 문장 맨 앞에 있어야 날짜 문장으로 알아본다 (simple_rule_chunker.is_date_sentence).
    날짜가 문장 중간·뒤에 있는 문서에서는 방문 시작을 놓친다. 그런 방문의 처방에는 규칙 4에 따라 날짜를 붙이지 않는다
    (이전 방문 날짜를 잘못 붙이지는 않지만, 날짜 연결 효과도 없다).
    날짜 인식 규칙을 넓히면 R0와 처방 묶기가 달라져 날짜 연결 효과만 비교할 수 없으므로 R0 규칙을 그대로 쓴다.

입력은 data/synthetic/records.jsonl의 text(원문)뿐이다. 정답 파일(data/gold/)은 읽지 않는다.
출력은 docs/schemas.md 3장 청크 형식, chunk_method는 "simple_rule_date"다.

실행 (저장소 최상위 폴더에서):
    python -m src.chunking.date_rule_chunker
    → 형식별 청크 수·토큰 수 출력 (R0와 비교)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.chunking.fixed_chunker import extract_dates, extract_drug_names, load_tokenizer
from src.chunking.sentence_splitter import DEFAULT_BACKEND
from src.chunking.simple_rule_chunker import (
    KIND_HEADER, KIND_PRESCRIPTION, group_sentences, is_date_sentence,
)

CHUNK_METHOD = "simple_rule_date"

# 날짜 문장이 새 방문이 아니라 과거 진료를 가리킨다는 표현 (규칙 5)
PAST_REFERENCE_WORDS = ("이전", "지난", "과거")

# 날짜 문장과 처방 구간을 이어 붙일 때 쓰는 구분자 (원문에 없는 글자는 이것 하나뿐)
JOINER = "\n"


def has_unrecognized_date(document_text: str, spans: list[tuple[int, int]]) -> bool:
    """묶음 안에 '날짜 문장이 아닌데 날짜 표현이 있는 문장'이 있는지 (R0가 방문 시작으로 못 알아보는 날짜)."""
    for s, e in spans:
        sentence = document_text[s:e]
        if not is_date_sentence(sentence) and extract_dates(sentence):
            return True
    return False


def is_past_reference(sentence: str, last_visit_date: str | None) -> bool:
    """날짜 문장이 새 방문 시작이 아니라 과거 진료 참조인지 (규칙 5).

    기록은 방문 날짜 순서로 쓰여 있으므로(records.jsonl 날짜 문장 2,844개 모두 직전보다 늦음, 2026-12-03 확인)
    직전 방문 날짜보다 늦지 않은 날짜는 새 방문이 아니다. 문서 첫 날짜처럼 비교할 날짜가 없을 때를 위해
    과거 표현("이전" 등)도 함께 본다.
    """
    if any(word in sentence for word in PAST_REFERENCE_WORDS):
        return True
    dates = extract_dates(sentence)
    return bool(dates and last_visit_date and dates[0] <= last_visit_date)


def chunk_document(document_text: str, document_id: str, patient_id: str,
                   splitter_backend: str = DEFAULT_BACKEND) -> list[dict[str, Any]]:
    """처방 청크마다 현재 방문의 날짜 문장을 붙여 청크를 생성.

    입력:
        document_text: 원본 문서 전체 텍스트 (records.jsonl의 text, 원문만 사용)
        document_id, patient_id: 식별자
        splitter_backend: 공통 문장 분리 방법 (기본 "rule")
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트 (chunk_method는 "simple_rule_date")
        metadata: chunk_kind("header" / "prescription"), date_span(붙인 날짜 문장 구간, 없으면 None)
    """
    if not document_text:
        return []

    tokenizer = load_tokenizer()
    chunks: list[dict[str, Any]] = []
    current_date: tuple[int, int] | None = None   # 현재 방문의 날짜 문장 구간
    last_visit_date: str | None = None            # 마지막으로 방문 시작으로 인정한 날짜 (YYYY-MM-DD)

    for group in group_sentences(document_text, splitter_backend):
        start, end = group["spans"][0][0], group["spans"][-1][1]

        if group["kind"] == KIND_HEADER:
            first_start, first_end = group["spans"][0]
            first_sentence = document_text[first_start:first_end]
            if is_date_sentence(first_sentence):
                if is_past_reference(first_sentence, last_visit_date):
                    # 과거 진료 참조 → 방문 날짜로 쓰지 않고, 현재 방문 날짜도 불확실하므로 붙이지 않는다
                    current_date = None
                else:
                    current_date = (first_start, first_end)
                    last_visit_date = extract_dates(first_sentence)[0]

        # 날짜 문장이 아닌 문장에 날짜가 있으면 새 방문이 시작됐을 수 있다 (예: "재진은 2026-02-01.").
        # R0는 이런 문장을 방문 경계로 보지 않으므로, 이전 방문 날짜를 이어 붙이면 잘못된 관계가 생긴다
        # → 이 묶음부터 다음 날짜 문장까지는 날짜를 붙이지 않는다 (보수적 처리, #20 리뷰).
        # 기존 데이터(records.jsonl 200명)에는 이런 문장이 없어 결과가 바뀌지 않는다 (2026-12-03 확인)
        if has_unrecognized_date(document_text, group["spans"]):
            current_date = None

        if group["kind"] == KIND_HEADER:
            source_spans = [(start, end)]
            date_span = None
        elif group["kind"] == KIND_PRESCRIPTION and current_date is not None:
            source_spans = [current_date, (start, end)]
            date_span = current_date
        else:
            # 문서 앞에 날짜 문장이 아직 없는 처방 → R0와 같이 처방 구간만
            source_spans = [(start, end)]
            date_span = None

        text = JOINER.join(document_text[s:e] for s, e in source_spans)
        chunks.append({
            "chunk_id": f"{document_id}-{CHUNK_METHOD}-{len(chunks) + 1:04d}",
            "patient_id": patient_id,
            "document_id": document_id,
            "chunk_method": CHUNK_METHOD,
            "text": text,
            "start": start,
            "end": end,
            "token_count": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
            "metadata": {
                "dates": extract_dates(text),
                "drugs": extract_drug_names(text),
                "chunk_kind": group["kind"],
                "date_span": list(date_span) if date_span else None,
            },
            "source_spans": [{"start": s, "end": e} for s, e in source_spans],
        })
    return chunks


def chunk_all_documents(records: list[dict[str, Any]],
                        splitter_backend: str = DEFAULT_BACKEND) -> list[dict[str, Any]]:
    """records.jsonl 항목 목록({document_id, patient_id, text, ...}) 전체를 날짜 포함 규칙으로 청킹."""
    all_chunks: list[dict[str, Any]] = []
    for rec in records:
        all_chunks.extend(chunk_document(rec["text"], rec["document_id"], rec["patient_id"], splitter_backend))
    return all_chunks


def main() -> None:
    """records.jsonl 전체를 청킹해서 형식별 청크 수·토큰 수를 R0와 비교해 출력한다."""
    import statistics

    import yaml

    from src.chunking import simple_rule_chunker

    root = Path(__file__).resolve().parents[2]
    with open(root / "configs" / "default.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(root / config["paths"]["records"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    backend = config.get("chunking", {}).get("sentence_splitter", DEFAULT_BACKEND)
    fmt_of = {r["document_id"]: r["format"] for r in records}
    for name, chunks in (("R0", simple_rule_chunker.chunk_all_documents(records, backend)),
                         ("날짜 포함", chunk_all_documents(records, backend))):
        for fmt in sorted(set(fmt_of.values())):
            sub = [c for c in chunks if fmt_of[c["document_id"]] == fmt]
            rx = [c["token_count"] for c in sub if c["metadata"]["chunk_kind"] == KIND_PRESCRIPTION]
            print(f"{name} {fmt}: 청크 {len(sub)}개, 처방 청크 토큰 평균 {statistics.mean(rx):.1f} / 최대 {max(rx)}")


if __name__ == "__main__":
    main()
