"""
AI-Hub 보조 데이터(71874, 71762, 71875)를 프로젝트 내부 형식으로 변환하는 모듈.

- 71874: 국문 원천 데이터만 사용 (공식 자료 검색용 참고 문서)
- 71762: 질문 말투만 참고 (generate_questions.py에서 질문 템플릿 참고용)
- 71875: 서술형 QA만 사용

CLAUDE.md 규칙: AI-Hub 71874, 71875 JSON은 encoding='utf-8-sig'로 연다.
변환 결과는 data/interim/에 저장하고, data/raw/ 원본은 수정하지 않는다.
"""

from __future__ import annotations

from typing import Any


def load_aihub_json(file_path: str) -> dict[str, Any]:
    """AI-Hub JSON 원본 파일을 로드.

    입력: file_path (data/raw/71874 또는 71875 하위 json 파일 경로)
    출력: 로드된 JSON dict
    주의: encoding='utf-8-sig'로 열어야 함 (CLAUDE.md 규칙)
    """
    raise NotImplementedError  # TODO: open(file_path, encoding="utf-8-sig") + json.load


def extract_source_documents_71874(raw_data: dict[str, Any]) -> list[str]:
    """71874 데이터에서 국문 원천 텍스트만 추출.

    입력: load_aihub_json()으로 읽은 71874 원본 dict
    출력: 국문 원천 문서 텍스트 리스트
    """
    raise NotImplementedError  # TODO: 71874 스키마에 맞춰 원천 텍스트 필드 추출


def extract_question_style_samples_71762(raw_data: dict[str, Any]) -> list[str]:
    """71762 데이터에서 질문 말투 참고용 샘플만 추출 (질문 문장만, 정답/문서는 사용 안 함).

    입력: 71762 원본 dict (또는 로드된 파일)
    출력: 질문 문장 리스트 (generate_questions.py에서 말투 참고용으로만 사용)
    """
    raise NotImplementedError  # TODO: 질문 필드만 추출


def extract_narrative_qa_71875(raw_data: dict[str, Any]) -> list[dict[str, Any]]:
    """71875 데이터에서 서술형 QA만 추출.

    입력: load_aihub_json()으로 읽은 71875 원본 dict
    출력: [{"question": ..., "answer": ...}, ...] 형태의 리스트
    """
    raise NotImplementedError  # TODO: 71875 스키마에 맞춰 서술형 QA 쌍 추출


def save_converted(data: list[Any], out_path: str) -> None:
    """변환 결과를 data/interim/에 저장.

    입력: data (추출된 리스트), out_path (저장 경로)
    출력: 없음 (파일로 저장)
    """
    raise NotImplementedError  # TODO: json.dump (ensure_ascii=False)
