"""
텍스트 정규화 모듈.

CLAUDE.md 규칙: 텍스트 정규화(NFKC, 공백, 날짜 형식, 단위, 복용 횟수 표현 통일)는
반드시 이 파일의 함수만 사용한다. 다른 파일에서 정규화 로직을 새로 만들지 않는다.

문서 원문은 바꾸지 않는다 (CLAUDE.md). 이 함수들은 원문에서 뽑은 표현을
채점·비교·메타데이터 추출할 때 같은 형식으로 맞추는 데만 쓴다.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal


# 날짜: "2026년 9월 3일", "26.9.3", "2026-9-3", "2026/09/03"
_DATE_RE = re.compile(r"(\d{4}|\d{2})\s*[년./-]\s*(\d{1,2})\s*[월./-]\s*(\d{1,2})\s*일?\.?")

# 용량: 숫자 + 단위. 단위 별칭 -> 표준 단위
_DOSE_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([a-zμ가-힣]+)", re.IGNORECASE)
_UNITS = {
    "mg": "mg", "밀리그램": "mg",
    "mcg": "mcg", "μg": "mcg", "ug": "mcg", "마이크로그램": "mcg",
    "u": "U", "단위": "U", "유닛": "U",
    "g": "g", "그램": "g",  # g은 아래에서 mg로 환산한다
}

# 복용 횟수
_PRN = {"필요시", "필요 시", "필요할 때", "필요할때", "prn"}
_FREQ_WORDS = {"qd": 1, "od": 1, "bid": 2, "tid": 3, "qid": 4, "아침저녁으로": 2, "아침 저녁으로": 2}
_KO_NUM = {"한": 1, "두": 2, "세": 3, "네": 4}
_FREQ_RE = re.compile(r"(?:1일|하루)에? ?(\d+|한|두|세|네) ?(?:회|번)")
_FREQ_CANON_RE = re.compile(r"(\d+)회/일")  # 이미 정규화된 값도 다시 받는다 (정답·예측 양쪽 정규화용)
# 기간이 생략된 복용 횟수: "1회", "1번", "한 번" (보조 정규화 지표 전용, normalize_frequency_period_omitted)
_FREQ_NO_PERIOD_RE = re.compile(r"(\d+|한|두|세|네) ?(?:회|번)")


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
    s = unicodedata.normalize("NFKC", date_str).strip()
    m = _DATE_RE.fullmatch(s)
    if not m:
        raise ValueError(f"날짜 표현을 해석할 수 없음: {date_str!r}")
    y, mo, d = (int(g) for g in m.groups())
    if y < 100:  # "26.9.3" 같은 두 자리 연도는 2000년대로 본다
        y += 2000
    return date(y, mo, d).isoformat()  # 없는 날짜(2월 30일 등)는 ValueError


def normalize_dose_unit(dose_str: str) -> str:
    """용량 단위 표기를 통일 (예: '㎎' -> 'mg').

    입력: "5㎎", "5 mg", "5mg" 등
    출력: "5mg" 형식으로 통일된 문자열
    """
    s = unicodedata.normalize("NFKC", dose_str).strip()  # NFKC: ㎎ -> mg, ㎍ -> μg
    m = _DOSE_RE.fullmatch(s)
    unit = _UNITS.get(m.group(2).lower()) if m else None
    if unit is None:
        raise ValueError(f"용량 표현을 해석할 수 없음: {dose_str!r}")
    n = Decimal(m.group(1).replace(",", ""))
    if unit == "g":
        n, unit = n * 1000, "mg"
    # 숫자 표준화: "5.0" -> "5", "0.60" -> "0.6" (format 'f'로 1E+2 같은 지수 표기를 막는다)
    return format(n.normalize(), "f") + unit


def normalize_frequency(freq_str: str) -> str:
    """복용 횟수 표현을 'N회/일' 형식으로 통일.

    입력: "하루 두 번", "1일 2회", "bid" 등 다양한 표현
    출력: "2회/일" 형식의 문자열

    참고: "하루 두 번"/"1일 2회"/"bid" -> "2회/일" 매핑표를 내부에 유지한다.
    """
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", freq_str)).strip().lower()
    s = s.replace(".", "")  # "b.i.d." -> "bid"
    m = _FREQ_CANON_RE.fullmatch(s)
    if m:
        return f"{int(m.group(1))}회/일"
    if s in _PRN:
        return "필요시"
    if s in _FREQ_WORDS:
        return f"{_FREQ_WORDS[s]}회/일"
    m = _FREQ_RE.fullmatch(s)
    if m:
        n = m.group(1)
        return f"{int(n) if n.isdigit() else _KO_NUM[n]}회/일"
    raise ValueError(f"복용 횟수 표현을 해석할 수 없음: {freq_str!r}")


def normalize_frequency_period_omitted(freq_str: str) -> str:
    """기간이 생략된 복용 횟수 표현을 'N회/일' 형식으로 바꾼다 (보조 정규화 지표 전용).

    입력: "1회", "1번", "한 번", "2 회" 등 "하루"/"1일"이 빠진 횟수 표현
    출력: "1회/일" 형식의 문자열

    주의: 기간이 없으므로 "하루"를 묻는 질문의 답일 때만 의미가 있다.
    공식 채점(normalize_frequency)에는 쓰지 않고, 질문 문맥을 고려한 보조 지표에서만 쓴다
    (팀 합의 2026-12-04: 하루 복용 횟수를 묻는 질문에서만 기간이 생략된 n회/n번을 인정).
    """
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", freq_str)).strip()
    m = _FREQ_NO_PERIOD_RE.fullmatch(s)
    if not m:
        raise ValueError(f"기간이 생략된 복용 횟수 표현이 아님: {freq_str!r}")
    n = m.group(1)
    return f"{int(n) if n.isdigit() else _KO_NUM[n]}회/일"



if __name__ == "__main__":
    # 자체 검사: python -m src.preprocess.normalize
    for x in ["1일 2회", "하루 두 번", "아침저녁으로", "bid", "BID", "하루 2번"]:
        assert normalize_frequency(x) == "2회/일", x
    for x in ["필요시", "필요 시", "필요할 때", "PRN"]:
        assert normalize_frequency(x) == "필요시", x
    assert normalize_frequency("하루 한 번") == "1회/일"
    for x in ["5㎎", "5 mg", "5밀리그램", "5MG"]:
        assert normalize_dose_unit(x) == "5mg", x
    for x in ["50mcg", "50㎍", "50 μg", "50마이크로그램"]:
        assert normalize_dose_unit(x) == "50mcg", x
    for x in ["10U", "10 단위", "10유닛"]:
        assert normalize_dose_unit(x) == "10U", x
    assert normalize_dose_unit("0.6mg") == "0.6mg"
    assert normalize_dose_unit("1,000mg") == "1000mg"
    # 리뷰 반영: 숫자 표준화, g -> mg 환산, 재정규화, 조사·마침표
    for x, want in [("5.0mg", "5mg"), ("0.60mg", "0.6mg"), ("100mg", "100mg"),
                    ("1g", "1000mg"), ("0.5 그램", "500mg"), ("1.25g", "1250mg")]:
        assert normalize_dose_unit(x) == want, x
    for x in ["5mg", "0.6mg", "50mcg", "10U"]:
        assert normalize_dose_unit(normalize_dose_unit(x)) == normalize_dose_unit(x), x
    for x in ["2회/일", "하루에 두 번", "1일에 2회", "b.i.d.", "B.I.D"]:
        assert normalize_frequency(x) == "2회/일", x
    assert normalize_frequency("p.r.n.") == "필요시"
    for x in ["1일 1회", "하루 세 번", "필요할 때", "아침저녁으로"]:
        assert normalize_frequency(normalize_frequency(x)) == normalize_frequency(x), x
    for x in ["2026년 9월 3일", "26.9.3", "2026-9-3", "2026-09-03", "2026/9/3"]:
        assert normalize_date(x) == "2026-09-03", x
    for bad in [(normalize_frequency, "가끔"), (normalize_dose_unit, "5알"), (normalize_date, "2026년 2월 30일")]:
        try:
            bad[0](bad[1])
            raise AssertionError(bad)
        except ValueError:
            pass
    # 보조 정규화: 기간이 생략된 횟수 (하루 복용 횟수 질문 전용)
    for x, want in [("1회", "1회/일"), ("1번", "1회/일"), ("한 번", "1회/일"), ("두번", "2회/일"), ("3 회", "3회/일")]:
        assert normalize_frequency_period_omitted(x) == want, x
    for bad in ["하루 1회", "주 1회", "1정", "가끔"]:
        try:
            normalize_frequency_period_omitted(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("normalize 자체 검사 통과")
