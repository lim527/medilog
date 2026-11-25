"""
Simple Rule 청킹 (R0): A안·B안 공통 규칙 기반 기준선.

청킹 계획서 4.11절·7.3절의 정의를 따른다.
    - 명확한 진료 날짜 변경 시 분리
    - 독립된 처방 항목 변경 시 분리
    - 동일 처방의 연속 설명은 유지
    - 불명확한 관계는 임의로 추정하지 않음
처방과 진료 날짜를 묶는 일(R2), 이전·현재 처방을 연결하는 일(R3)은 하지 않는다.
그래서 날짜·진단 같은 방문 머리말은 그 방문의 첫 처방에 붙이지 않고 따로 청크 하나가 된다
(첫 처방에만 날짜가 붙으면 처방마다 날짜 정보가 달라져 기준선이 일관되지 않기 때문).

입력은 data/synthetic/records.jsonl의 text(원문)뿐이다. 정답 파일(data/gold/)은 읽지 않는다.
원문에서 알 수 있는 것만 쓴다.
    - 문장 위치: 공통 문장 분리 함수 (src/chunking/sentence_splitter.py)
    - 약물명: configs/drug_list.csv의 약 이름 사전 (fixed_chunker.load_drug_names)
    - 날짜 문장: 문장 첫머리의 날짜 표현 ("진료일: 2026-05-15", "2026년 5월 15일 ...")

문장 단위 판단 (위에서부터 처음 맞는 것 하나):
    1. 날짜 문장 → 새 방문 시작. 지금까지의 청크를 닫고 머리말 청크를 연다.
    2. 약물명이 없는 문장 → 앞 청크에 이어 붙인다 (진단, "처방:" 줄, "용량은 40mg이며 ...",
       "이전에는 20mg 복용하였다", "두 약은 모두 1일 2회 ..." 같은 연속 설명).
    3. 약물명이 있는 문장
       - 앞 청크가 처방 청크이고 이 문장의 약물이 모두 앞 청크에 이미 나온 약이면(부분집합)
         → 같은 처방의 연속 설명으로 보고 이어 붙인다
         (예: "비소프롤롤 대신 같은 계열인 메토프롤롤로 변경하였다." → "메토프롤롤은 50mg을 1일 2회 복용한다.")
       - 그 밖에는 → 새 처방 청크를 연다
       한 문장에 약이 여러 개면(다중 처방 문장) 문장 경계 단위로는 나눌 수 없으므로 그 문장 전체가 청크 하나가 된다.
       한계: 다중 처방 문장 바로 뒤에 그중 한 약의 새 처방이 오면 이어 붙여진다 (현재 데이터에는 없음).

평가 (python -m src.evaluation.evaluate_chunk_boundaries, 2026-11-23 파일럿 데이터):
    - 처방 문장끼리의 경계 F1 1.0 (서술형·표형), 처방 보존율 336/336 (두 형식 모두)
    - 전체 경계 F1 약 0.86: 머리말(날짜·진단)과 첫 처방 사이를 일부러 나누기 때문 (gold 라벨은 0)

출력은 docs/schemas.md 3장 청크 형식, chunk_method는 "simple_rule"이다.
청크 text는 원문의 연속 구간 그대로다 (source_spans 1개).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.chunking.fixed_chunker import extract_dates, extract_drug_names, load_drug_names, load_tokenizer
from src.chunking.sentence_splitter import DEFAULT_BACKEND, split_sentence_spans

CHUNK_METHOD = "simple_rule"

# 문장 첫머리의 날짜 표현: "진료일: 2026-05-15", "2026년 5월 15일", "2026.05.15", "2026/5/15"
_DATE_AT_START = re.compile(r"^(?:진료일\s*[:：]\s*)?\d{4}\s*(?:년|[-./])\s*\d{1,2}\s*(?:월|[-./])\s*\d{1,2}")

KIND_HEADER = "header"           # 날짜·진단 등 방문 머리말 (처방 없음)
KIND_PRESCRIPTION = "prescription"


def is_date_sentence(sentence: str) -> bool:
    """문장이 진료 날짜로 시작하는지 (원문만 보고 판단)."""
    return bool(_DATE_AT_START.match(sentence.strip()))


def find_drugs(sentence: str) -> list[str]:
    """문장에 나오는 약물명 (configs/drug_list.csv 사전, 긴 이름부터 겹치지 않게 찾음, 등장 순서)."""
    found: list[tuple[int, str]] = []
    taken = [False] * len(sentence)
    for name in sorted(load_drug_names(), key=len, reverse=True):
        for m in re.finditer(re.escape(name), sentence):
            if not any(taken[m.start():m.end()]):
                for i in range(m.start(), m.end()):
                    taken[i] = True
                found.append((m.start(), name))
    seen: list[str] = []
    for _, name in sorted(found):
        if name not in seen:
            seen.append(name)
    return seen


def group_sentences(document_text: str, splitter_backend: str = DEFAULT_BACKEND) -> list[dict[str, Any]]:
    """문장을 R0 규칙으로 묶은 그룹 목록.

    출력: [{"kind": "header"|"prescription", "drugs": [...], "spans": [(start, end), ...]}, ...]
    """
    groups: list[dict[str, Any]] = []
    for start, end in split_sentence_spans(document_text, backend=splitter_backend):
        sentence = document_text[start:end]
        drugs = find_drugs(sentence)
        current = groups[-1] if groups else None

        if is_date_sentence(sentence):
            # 규칙 1: 새 방문 → 머리말 청크 시작
            groups.append({"kind": KIND_HEADER, "drugs": [], "spans": [(start, end)]})
        elif not drugs:
            # 규칙 2: 약물명 없는 문장 → 앞 청크에 이어 붙임 (문서 맨 앞이면 머리말로 시작)
            if current is None:
                groups.append({"kind": KIND_HEADER, "drugs": [], "spans": [(start, end)]})
            else:
                current["spans"].append((start, end))
        elif current is not None and current["kind"] == KIND_PRESCRIPTION and set(drugs) <= set(current["drugs"]):
            # 규칙 3-1: 같은 약물 집합 → 같은 처방의 연속 설명
            current["spans"].append((start, end))
        else:
            # 규칙 3-2: 새 처방 항목
            groups.append({"kind": KIND_PRESCRIPTION, "drugs": drugs, "spans": [(start, end)]})
    return groups


def chunk_document(document_text: str, document_id: str, patient_id: str,
                   splitter_backend: str = DEFAULT_BACKEND) -> list[dict[str, Any]]:
    """처방 항목 단위로 청크를 생성 (R0).

    입력:
        document_text: 원본 문서 전체 텍스트 (records.jsonl의 text, 원문만 사용)
        document_id, patient_id: 식별자
        splitter_backend: 공통 문장 분리 방법 (기본 "rule")
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트 (chunk_method는 "simple_rule")
        metadata에 "chunk_kind"("header" / "prescription")를 함께 기록한다 (분석용).
    """
    if not document_text:
        return []

    tokenizer = load_tokenizer()
    chunks: list[dict[str, Any]] = []
    for group in group_sentences(document_text, splitter_backend):
        start, end = group["spans"][0][0], group["spans"][-1][1]
        text = document_text[start:end]
        token_count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        chunks.append({
            "chunk_id": f"{document_id}-{CHUNK_METHOD}-{len(chunks) + 1:04d}",
            "patient_id": patient_id,
            "document_id": document_id,
            "chunk_method": CHUNK_METHOD,
            "text": text,
            "start": start,
            "end": end,
            "token_count": token_count,
            "metadata": {
                "dates": extract_dates(text),
                "drugs": extract_drug_names(text),
                "chunk_kind": group["kind"],
            },
            "source_spans": [{"start": start, "end": end}],
        })
    return chunks


def chunk_all_documents(records: list[dict[str, Any]],
                        splitter_backend: str = DEFAULT_BACKEND) -> list[dict[str, Any]]:
    """records.jsonl 항목 목록({document_id, patient_id, text, ...}) 전체를 R0로 청킹."""
    all_chunks: list[dict[str, Any]] = []
    for rec in records:
        all_chunks.extend(chunk_document(rec["text"], rec["document_id"], rec["patient_id"], splitter_backend))
    return all_chunks


def main() -> None:
    """records.jsonl 전체를 R0로 청킹해서 형식별 청크 수·토큰 수를 출력한다."""
    import statistics

    import yaml

    root = Path(__file__).resolve().parents[2]
    with open(root / "configs" / "default.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(root / config["paths"]["records"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    backend = config.get("chunking", {}).get("sentence_splitter", DEFAULT_BACKEND)
    chunks = chunk_all_documents(records, backend)
    fmt_of = {r["document_id"]: r["format"] for r in records}
    for fmt in sorted(set(fmt_of.values())):
        sub = [c for c in chunks if fmt_of[c["document_id"]] == fmt]
        tokens = [c["token_count"] for c in sub]
        kinds = [c["metadata"]["chunk_kind"] for c in sub]
        print(f"{fmt}: 청크 {len(sub)}개 (처방 {kinds.count(KIND_PRESCRIPTION)}, 머리말 {kinds.count(KIND_HEADER)}), "
              f"토큰 평균 {statistics.mean(tokens):.1f} / 최대 {max(tokens)}")


if __name__ == "__main__":
    main()
