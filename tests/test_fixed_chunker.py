"""Fixed-size 청킹의 원문 및 식별자 보존 테스트."""

import json
from pathlib import Path

from src.chunking.fixed_chunker import chunk_document
from src.retrieval.build_indexes import load_config


def main():
    # 프로젝트 공통 설정을 불러온다.
    config = load_config()

    project_root = Path(__file__).resolve().parents[1]

    # 설정에 정의된 원본 문서 경로를 사용한다.
    records_path = project_root / config["paths"]["records"]

    # 설정에 정의된 청크 크기 후보를 사용한다.
    chunk_sizes = config["chunking"]["chunk_size_candidates"]

    # 청크 크기별 결과 저장
    results = {}

    for chunk_size in chunk_sizes:
        document_count = 0
        chunk_count = 0

        with records_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)

                document_id = record["document_id"]
                patient_id = record["patient_id"]
                document_text = record["text"]

                # 현재 청크 크기로 문서를 분할한다.
                chunks = chunk_document(
                    document_text=document_text,
                    document_id=document_id,
                    patient_id=patient_id,
                    chunk_size=chunk_size,
                )

                # 청크별 식별자와 원본 위치를 검증한다.
                for chunk in chunks:
                    assert chunk["document_id"] == document_id
                    assert chunk["patient_id"] == patient_id
                    assert chunk["chunk_method"] == f"fixed_{chunk_size}"

                    start = chunk["start"]
                    end = chunk["end"]

                    # 모든 청크는 실제 원본 문자의 구간을 포함해야 한다.
                    assert end > start

                    assert chunk["text"] == document_text[start:end]
                    assert chunk["source_spans"] == [
                        {"start": start, "end": end}
                    ]
                    assert chunk["token_count"] <= chunk_size

                # overlap=0이므로 원본 문서가 복원되어야 한다.
                assert "".join(c["text"] for c in chunks) == document_text

                document_count += 1
                chunk_count += len(chunks)

        results[chunk_size] = chunk_count

        print(
            f"chunk_size={chunk_size}: "
            f"문서 {document_count}개, 청크 {chunk_count}개 - 통과"
        )

    print("\n청크 크기별 결과:", results)
    print("전체 청크 크기 검증: 통과")

def test_overlap():
    """overlap이 있는 경우 청크의 겹침과 원본 위치를 검증한다."""

    text = "2026-10-01 암로디핀 5mg을 복용합니다. " * 30

    chunks = chunk_document(
        document_text=text,
        document_id="P001-narrative",
        patient_id="P001",
        chunk_size=64,
        overlap=16,
    )

    # 각 청크가 원본 문서의 올바른 구간을 가리키는지 확인한다.
    for chunk in chunks:
        start = chunk["start"]
        end = chunk["end"]

        assert chunk["text"] == text[start:end]
        assert chunk["token_count"] <= 64

    # 인접한 청크의 문자 구간이 서로 겹치는지 확인한다.
    for i in range(1, len(chunks)):
        assert chunks[i]["start"] < chunks[i - 1]["end"]

    # 마지막 청크가 원본 문서의 끝까지 포함하는지 확인한다.
    assert chunks[-1]["end"] == len(text)

    print("overlap=16 검증: 통과")

def test_edge_cases():
    """빈 문서와 짧은 문서의 청킹 결과를 검증한다."""

    # 빈 문서는 청크를 생성하지 않는다.
    empty_chunks = chunk_document(
        document_text="",
        document_id="P001-narrative",
        patient_id="P001",
        chunk_size=64,
    )

    assert empty_chunks == []

    # 공백과 줄바꿈만 있는 문서는 청크를 생성하지 않는다.
    whitespace_chunks = chunk_document(
        document_text="   \n   ",
        document_id="P001-narrative",
        patient_id="P001",
        chunk_size=64,
    )

    assert whitespace_chunks == []

    # 청크 크기보다 짧은 문서는 하나의 청크로 생성한다.
    short_text = "2026-10-01 암로디핀 5mg 처방"

    short_chunks = chunk_document(
        document_text=short_text,
        document_id="P001-narrative",
        patient_id="P001",
        chunk_size=64,
    )

    assert len(short_chunks) == 1
    assert short_chunks[0]["text"] == short_text
    assert short_chunks[0]["start"] == 0
    assert short_chunks[0]["end"] == len(short_text)

    print("빈 문서 및 짧은 문서 검증: 통과")

def test_chunk_boundary():
    """청크 경계에서 약물명이 분리되는 경우를 확인한다."""

    text = "환자는 암로디핀 5mg을 복용합니다. " * 20

    chunks = chunk_document(
        document_text=text,
        document_id="P001-narrative",
        patient_id="P001",
        chunk_size=8,
    )

    # 청크별 텍스트와 약물명 메타데이터를 출력한다.
    for i, chunk in enumerate(chunks, start=1):
        print(
            f"청크 {i}: {chunk['text']!r}, "
            f"약물명: {chunk['metadata']['drugs']}"
        )

    # 청크를 연결하면 원문이 복원되어야 한다.
    assert "".join(c["text"] for c in chunks) == text

    # 원문에는 약물명이 존재한다.
    assert "암로디핀" in text

    # 약물명이 청크 경계에서 분리되는 사례가 있는지 확인한다.
    split_drug_found = False

    for i in range(len(chunks) - 1):
        left_text = chunks[i]["text"]
        right_text = chunks[i + 1]["text"]

        # 두 청크의 경계를 기준으로 약물명이 분리되었는지 확인한다.
        for split_pos in range(1, len("암로디핀")):
            left_part = "암로디핀"[:split_pos]
            right_part = "암로디핀"[split_pos:]

            if left_text.endswith(left_part) and right_text.startswith(right_part):
                split_drug_found = True

                # 분리된 약물명이 각 청크의 메타데이터에 없는지 확인한다.
                assert "암로디핀" not in chunks[i]["metadata"]["drugs"]
                assert "암로디핀" not in chunks[i + 1]["metadata"]["drugs"]

    assert split_drug_found, "약물명이 청크 경계에서 분리된 사례가 없습니다."

    print("청크 경계 검증: 통과")

def test_fixed_chunker():
    main()

if __name__ == "__main__":
    main()
    test_overlap()
    test_edge_cases()
    test_chunk_boundary()