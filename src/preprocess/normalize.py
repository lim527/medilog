"""
텍스트 정규화 모듈.

CLAUDE.md 규칙: 텍스트 정규화(NFKC, 공백, 날짜 형식, 단위, 복용 횟수 표현 통일)는
반드시 이 파일의 함수만 사용한다. 다른 파일에서 정규화 로직을 새로 만들지 않는다.

이 모듈은 가상 환자 기록 생성(generate_patients.py, render_records.py)과
AI-Hub 데이터 변환(convert_aihub.py) 양쪽에서 공통으로 호출된다.
"""

from __future__ import annotations


def normalize_text(text: str) -> str:
    """유니코드 NFKC 정규화 + 공백 정리.

    입력: 원본 문자열 (전각 문자, 중복 공백 등이 섞여 있을 수 있음)
    출력: NFKC 정규화되고 공백이 정리된 문자열
    """
    raise NotImplementedError  # TODO: unicodedata.normalize("NFKC", text) + 공백 정리


def normalize_date(date_str: str) -> str:
    """다양한 날짜 표기를 'YYYY-MM-DD' 형식으로 통일.

    입력: "2026년 9월 3일", "26.9.3", "2026-9-3" 등 다양한 날짜 표기
    출력: "2026-09-03" 형식의 문자열
    """
    raise NotImplementedError  # TODO: 정규식/datetime으로 날짜 패턴 파싱 후 통일


def normalize_dose_unit(dose_str: str) -> str:
    """용량 단위 표기를 통일 (예: '㎎' -> 'mg').

    입력: "5㎎", "5 mg", "5mg" 등
    출력: "5mg" 형식으로 통일된 문자열
    """
    raise NotImplementedError  # TODO: ㎎ -> mg 등 단위 치환 규칙 적용


def normalize_frequency(freq_str: str) -> str:
    """복용 횟수 표현을 'N회/일' 형식으로 통일.

    입력: "하루 두 번", "1일 2회", "bid" 등 다양한 표현
    출력: "2회/일" 형식의 문자열

    참고: "하루 두 번"/"1일 2회"/"bid" -> "2회/일" 매핑표를 내부에 유지한다.
    """
    raise NotImplementedError  # TODO: 표현 -> 횟수 매핑 딕셔너리 기반 치환


def normalize_record_text(text: str) -> str:
    """진료 기록 전체 텍스트에 위 정규화 함수들을 순서대로 적용하는 통합 함수.

    입력: 정규화 전 진료 기록 원문
    출력: normalize_text -> normalize_date -> normalize_dose_unit -> normalize_frequency
          가 모두 적용된 최종 텍스트
    """
    raise NotImplementedError  # TODO: 위 함수들을 조합해서 호출
