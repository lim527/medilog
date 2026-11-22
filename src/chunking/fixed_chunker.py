"""
Fixed-size 청킹: 문서를 고정된 토큰 수 단위로 잘라내는 베이스라인 방법.

약물명/용량/날짜 같은 관계는 전혀 고려하지 않고, 단순히 chunk_size 토큰마다
자르는 비교 기준(baseline)이다. configs/default.yaml의 chunk_size_candidates
(64/128/256/512/1024) 각각에 대해 실행해서 비교한다.

출력은 docs/schemas.md의 "청크" 공통 스키마를 따른다.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from transformers import AutoTokenizer
from src.preprocess.normalize import normalize_date

@lru_cache(maxsize=1)
def load_tokenizer():
    """공통 청킹 토크나이저를 불러온다.

    입력:
        없음 (configs/default.yaml의 설정 사용)
    출력:
        KURE-v1 Fast tokenizer
    """
    config_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tokenizer_name = config["chunking"]["tokenizer"]

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError("문자 오프셋을 지원하는 Fast tokenizer가 필요합니다.")

    return tokenizer

@lru_cache(maxsize=1)
def load_drug_names() -> list[str]:
    """약물 목록 CSV에서 약물명을 불러온다.

    입력: 없음 (configs/drug_list.csv 사용)
    출력: 약물명 리스트
    """
    drug_list_path = Path(__file__).resolve().parents[2] / "configs" / "drug_list.csv"

    with drug_list_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        drug_names = [
            row["name"].strip()
            for row in reader
            if row["name"].strip()
        ]

    return drug_names

def extract_drug_names(chunk_text: str) -> list[str]:
    """청크 텍스트에 등장하는 약물명을 추출한다.

    입력: 원본 청크 텍스트
    출력: 청크에 등장하는 약물명 리스트
    """
    drug_names = load_drug_names()

    # 실제 청크에 등장하는 약물명만 추출한다.
    found_drugs = [
        name for name in drug_names
        if name in chunk_text
    ]

    return found_drugs

def extract_dates(chunk_text: str) -> list[str]:
    """청크 텍스트에서 날짜를 추출하고 표준 형식으로 변환한다.

    입력: 원본 청크 텍스트
    출력: YYYY-MM-DD 형식의 날짜 리스트
    """
    # 원문에서 날짜 표현을 찾는다.
    date_pattern = (
        r"(?:\d{4}|\d{2})\s*[년./-]\s*"
        r"\d{1,2}\s*[월./-]\s*"
        r"\d{1,2}\s*일?\.?"
    )

    matches = re.findall(date_pattern, chunk_text)

    dates = []

    for match in matches:
        try:
            # 기존 정규화 함수를 사용해 날짜 형식을 통일한다.
            normalized_date = normalize_date(match)

            # 중복 날짜는 한 번만 저장한다.
            if normalized_date not in dates:
                dates.append(normalized_date)

        except ValueError:
            # 잘못된 날짜 표현은 메타데이터에 포함하지 않는다.
            continue

    return dates

def chunk_document(document_text: str, document_id: str, patient_id: str, chunk_size: int, overlap: int = 0) -> list[dict[str, Any]]:
    """문서를 고정 크기(chunk_size 토큰)로 분할.

    입력:
        document_text: 원본 문서 전체 텍스트
        document_id, patient_id: 식별자
        chunk_size: 청크당 토큰 수 (configs/default.yaml의 chunk_size_candidates 중 하나)
        overlap: 청크 간 겹치는 토큰 수 (기본 0)
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트
        (chunk_method는 "fixed_{chunk_size}" 형태로 기록)
    """
    # 청크 크기는 양의 정수여야 한다.
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상의 정수여야 합니다.")

    # overlap은 0 이상이고 chunk_size보다 작아야 한다.
    if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < chunk_size:
        raise ValueError("overlap은 0 이상, chunk_size 미만이어야 합니다.")

    # 빈 문서는 청크를 생성하지 않는다.
    if not document_text:
        return []

    # 공통 토크나이저를 불러온다.
    tokenizer = load_tokenizer()

    # 특수 토큰을 제외하고 원본 문서를 토큰화한다.
    encoded = tokenizer(
        document_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    # 토큰 ID와 원본 문서 기준 문자 위치를 가져온다.
    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    # 토큰화 결과가 비어 있으면 청크를 생성하지 않는다.
    if not token_ids:
        return []

    # 생성한 청크를 저장할 리스트
    chunks = []

    # 한 번에 이동할 토큰 수
    step = chunk_size - overlap

    # 토큰을 chunk_size 단위로 분할한다.
    for token_start in range(0, len(token_ids), step):

        # 현재 청크에 포함할 마지막 토큰 위치
        token_end = min(token_start + chunk_size, len(token_ids))

        # 마지막 토큰까지 포함하는 청크를 생성했는지 확인한다.
        is_last_chunk = token_end == len(token_ids)

        # 현재 청크의 원본 문자 시작 위치
        if token_start == 0:
            char_start = 0
        else:
            char_start = offsets[token_start][0]

        # 현재 청크의 원본 문자 끝 위치
        if token_end == len(token_ids):
            char_end = len(document_text)
        else:
            char_end = offsets[token_end][0]

        # 원본 문서에서 해당 구간을 그대로 추출한다.
        chunk_text = document_text[char_start:char_end]

        # 현재 청크에 해당하는 토큰 수
        token_count = token_end - token_start

        # 현재 청크에 등장하는 약물명을 추출한다.
        drugs = extract_drug_names(chunk_text)

        # 현재 청크에 등장하는 날짜를 추출한다.
        dates = extract_dates(chunk_text)

        # 문서 ID, 청킹 방법, 순번을 조합하여 청크 ID를 생성한다.
        chunk_id = f"{document_id}-fixed_{chunk_size}-{len(chunks) + 1:04d}"

        # 공통 청크 스키마에 맞춰 결과를 생성한다.
        chunk = {
            "chunk_id": chunk_id,
            "patient_id": patient_id,
            "document_id": document_id,
            "chunk_method": f"fixed_{chunk_size}",
            "text": chunk_text,
            "start": char_start,
            "end": char_end,
            "token_count": token_count,
            "metadata": {
                "dates": dates,
                "drugs": drugs,
            },
            "source_spans": [
                {"start": char_start, "end": char_end}
            ],
        }

        # 생성한 청크를 리스트에 추가한다.
        chunks.append(chunk)

        # 마지막 토큰까지 처리했으면 반복을 종료한다.
        if is_last_chunk:
            break

    return chunks


def chunk_all_documents(documents: dict[str, str], chunk_size: int) -> list[dict[str, Any]]:
    """여러 문서에 대해 chunk_document()를 반복 실행.

    입력: documents ({document_id: text} 매핑), chunk_size
    출력: 모든 문서의 청크를 합친 리스트
    """
    # 모든 문서에서 생성한 청크를 저장할 리스트
    all_chunks = []

    # 문서별로 청킹을 수행한다.
    for document_id, document_text in documents.items():

        # 문서 ID에서 환자 ID를 추출한다.
        if document_id.endswith("-narrative"):
            patient_id = document_id.removesuffix("-narrative")
        elif document_id.endswith("-table"):
            patient_id = document_id.removesuffix("-table")
        else:
            raise ValueError(f"지원하지 않는 document_id 형식: {document_id}")

        # 문서 하나를 Fixed-size 방식으로 청킹한다.
        chunks = chunk_document(
            document_text=document_text,
            document_id=document_id,
            patient_id=patient_id,
            chunk_size=chunk_size,
        )

        # 생성된 청크를 전체 리스트에 추가한다.
        all_chunks.extend(chunks)

    return all_chunks
