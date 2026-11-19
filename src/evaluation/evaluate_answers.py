"""
답변(answer) 품질 평가 모듈.

generate_answer.py가 생성한 답변을 data/evaluation/의 정답(answer 필드)과 비교해서
정확도와 오연결을 평가한다. 이 모듈만 정답 JSON과 정답 필드를 직접 읽는다 (CLAUDE.md 규칙).

채점 방식 (팀 공유용)
1. 정답 값의 종류(용량 / 복용 횟수 / 약 이름 / 중단)를 보고, 생성 답변에서 "같은 종류"의 값만 뽑는다.
   예) 용량 질문이면 답변 속 횟수·약 이름은 무시하고 용량만 본다.
2. 뽑은 값은 normalize.py 함수(normalize_dose_unit, normalize_frequency, normalize_date)로
   정규화한 뒤 정답과 비교한다. (값을 "찾는" 정규식만 여기 두고, "바꾸는" 로직은 만들지 않는다)
3. 결과는 3단계로 매긴다.
   - exact   : 뽑은 값이 정답 하나뿐 -> answer_correct = 1
   - contains: 정답도 있지만 다른 값도 같이 말함 (예: "160mg에서 320mg으로") -> 0, 따로 집계
   - wrong   : 정답 값이 없음 -> 0
   공식 정확도는 exact만 인정한다. 그래서 답변 생성 프롬프트는 "값만 짧게" 답하도록 하는 게 유리하다.
4. 약 이름 질문은 질문에 이미 나온 약 이름(예: "발사르탄 대신 지금 먹는 약?"의 발사르탄)을
   답변에서 따라 말해도 감점하지 않도록 뺀 뒤 비교한다.
5. 오연결(mislink): 오답(wrong)이면서, 답한 값이 그 환자의 "정답이 아닌 다른 처방"
   (다른 약 또는 다른 날짜)의 값과 일치하면 1. 기록에 없는 값을 지어낸 오답은 0.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from statistics import mean
from typing import Any

from src.preprocess.normalize import normalize_date, normalize_dose_unit, normalize_frequency

# ---------------------------------------------------------------------------
# 값 "찾기" 정규식 (정규화는 normalize.py가 한다)
# ---------------------------------------------------------------------------

_DOSE_FIND = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*(?:mg|mcg|μg|ug|㎎|㎍|밀리그램|마이크로그램|그램|단위|유닛|U|g)(?![a-zA-Z])",
    re.IGNORECASE,
)
_FREQ_FIND = re.compile(
    r"(?:1일|하루)에? ?(?:\d+|한|두|세|네) ?(?:회|번)"
    r"|\d+회/일"
    r"|필요할 ?때|필요 ?시"
    r"|아침 ?저녁으로"
    r"|(?<![a-z])(?:b\.?i\.?d|t\.?i\.?d|q\.?i\.?d|qd|od|p\.?r\.?n)\.?(?![a-z])",
    re.IGNORECASE,
)
_DATE_FIND = re.compile(r"(?:\d{4}|\d{2})\s*[년./-]\s*\d{1,2}\s*[월./-]\s*\d{1,2}\s*일?")
_STOP_FIND = re.compile(r"중단|끊|복용하지 않|복용 안|드시지 않|안 드|먹지 않|안 먹|더 이상 (?:복용|드시|먹)")
_STOP_NEG = re.compile(r"중단하지 않|중단 안|끊지 않|끊지 마")

STOP = "중단"


def load_drug_names(drug_list_csv: str) -> list[str]:
    """configs/drug_list.csv의 name 열. 긴 이름부터 찾도록 길이 내림차순으로 반환."""
    with open(drug_list_csv, encoding="utf-8-sig") as f:
        names = [row["name"] for row in csv.DictReader(f)]
    return sorted(names, key=len, reverse=True)


def _find_drugs(text: str, drug_names: list[str]) -> list[str]:
    """긴 이름부터 찾고, 찾은 자리는 지워서 '니트로글리세린 설하정' 안의 짧은 이름이 또 잡히지 않게 한다."""
    found = []
    for name in drug_names:
        if name in text:
            found.append(name)
            text = text.replace(name, " " * len(name))
    return found


def _safe(fn, values):
    out = []
    for v in values:
        try:
            out.append(fn(v))
        except ValueError:
            pass  # 찾았지만 해석 못 한 표현은 버린다
    return out


def extract_answer_fields(answer_text: str, drug_names: list[str] | None = None) -> dict[str, Any]:
    """답변 문장에서 약물명/용량/횟수/날짜/중단 표현을 모두 찾아 정규화한다.

    입력: answer_text (생성 답변 또는 정답 문자열), drug_names (load_drug_names 결과. 없으면 약 이름은 안 찾음)
    출력: {"drug": [...], "dose": [...], "freq": [...], "date": [...], "stop": bool}
          각 목록은 중복 없이 나온 순서대로, 정규화된 값.
    """
    text = unicodedata.normalize("NFKC", answer_text)  # 찾기 전에 ㎎ -> mg 등 (원문 보존 대상이 아닌 답변 문자열)
    uniq = lambda xs: list(dict.fromkeys(xs))
    return {
        "drug": uniq(_find_drugs(text, drug_names)) if drug_names else [],
        "dose": uniq(_safe(normalize_dose_unit, (m.group() for m in _DOSE_FIND.finditer(text)))),
        "freq": uniq(_safe(normalize_frequency, (m.group() for m in _FREQ_FIND.finditer(text)))),
        "date": uniq(_safe(normalize_date, (m.group() for m in _DATE_FIND.finditer(text)))),
        "stop": bool(_STOP_FIND.search(text)) and not _STOP_NEG.search(text),
    }


# ---------------------------------------------------------------------------
# 정답 판정
# ---------------------------------------------------------------------------

def answer_field(gold_answer: str, drug_names: list[str] | None = None) -> tuple[str, str]:
    """정답 문자열이 어떤 종류의 값인지와 정규화 값을 돌려준다: ("stop"|"dose"|"freq"|"drug", 값)."""
    if gold_answer == STOP:
        return "stop", STOP
    for field, fn in (("freq", normalize_frequency), ("dose", normalize_dose_unit)):
        try:
            return field, fn(gold_answer)
        except ValueError:
            pass
    if drug_names is None or gold_answer in drug_names:
        return "drug", gold_answer
    raise ValueError(f"정답 값의 종류를 알 수 없음: {gold_answer!r}")


def match_answer(predicted_answer: str, gold_answer: str, drug_names: list[str] | None = None,
                 question_text: str = "") -> str:
    """생성 답변을 정답과 비교해 "exact" / "contains" / "wrong"을 돌려준다 (모듈 설명 3번)."""
    field, gold = answer_field(gold_answer, drug_names)
    got = extract_answer_fields(predicted_answer, drug_names)
    if field == "stop":
        if not got["stop"]:
            return "wrong"
        return "contains" if (got["dose"] or got["freq"]) else "exact"
    values = got[field]
    if field == "drug":
        in_question = set(_find_drugs(unicodedata.normalize("NFKC", question_text), drug_names or []))
        values = [v for v in values if v not in in_question or v == gold]
    if gold not in values:
        return "wrong"
    return "exact" if len(values) == 1 else "contains"


def is_answer_correct(predicted_answer: str, gold_answer: str, drug_names: list[str] | None = None,
                      question_text: str = "") -> bool:
    """생성된 답변이 정답과 일치하는지 (exact만 정답).

    입력: predicted_answer (generate_answer 결과), gold_answer (평가 질문의 answer 필드),
          drug_names (약 이름 질문 채점용), question_text (질문에 나온 약 이름 제외용)
    출력: 정답 여부
    """
    return match_answer(predicted_answer, gold_answer, drug_names, question_text) == "exact"


def _other_rx_values(patient: dict[str, Any], gold_rx_ids: list[str]) -> dict[str, set[str]]:
    """정답 처방이 아닌 그 환자의 모든 처방에서 나올 수 있는 값 (정규화)."""
    gold = set(gold_rx_ids)
    vals: dict[str, set[str]] = {"dose": set(), "freq": set(), "drug": set()}
    for v in patient["visits"]:
        for rx in v["prescriptions"]:
            if rx["rx_id"] in gold:
                continue
            vals["drug"].add(rx["drug"])
            if rx["dose"]:
                vals["dose"].update(_safe(normalize_dose_unit, [rx["dose"]]))
            if rx["freq"]:
                vals["freq"].update(_safe(normalize_frequency, [rx["freq"]]))
    return vals


def is_mislink_error(predicted_answer: str, question: dict[str, Any], patient: dict[str, Any],
                     drug_names: list[str] | None = None) -> bool:
    """처방 오연결 오류: 오답(wrong)인데, 답한 값이 정답이 아닌 다른 처방의 값과 일치하는지.

    입력:
        predicted_answer: 생성 답변
        question: 평가 질문 dict (answer, gold_rx_ids, question 포함)
        patient: data/gold/patients.jsonl의 그 환자 dict
        drug_names: load_drug_names 결과
    출력: True/False. contains(정답과 다른 값을 같이 말함)는 오연결로 세지 않는다.
    """
    if match_answer(predicted_answer, question["answer"], drug_names, question["question"]) != "wrong":
        return False
    field, _ = answer_field(question["answer"], drug_names)
    got = extract_answer_fields(predicted_answer, drug_names)
    others = _other_rx_values(patient, question["gold_rx_ids"])
    if field == "stop":
        # "중단"이 정답인데 계속 먹는다고 답한 경우: 말한 용량·횟수가 예전 처방 값이면 오연결
        return bool(set(got["dose"]) & others["dose"] or set(got["freq"]) & others["freq"])
    if field == "drug":
        in_question = set(_find_drugs(unicodedata.normalize("NFKC", question["question"]), drug_names or []))
        # 질문에 나온 약 이름을 따라 말한 것은 빼고 본다 ("발사르탄 대신 ○○" / "기록에 없어요" 구분 불가)
        return bool((set(got["drug"]) - in_question) & others["drug"])
    return bool(set(got[field]) & others[field])


# ---------------------------------------------------------------------------
# 전체 집계
# ---------------------------------------------------------------------------

def _pair(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]]):
    """질문과 생성 답변을 짝짓는다. 답변에 qid가 있으면 qid로, 없으면 순서로 (질문 문장 일치 확인)."""
    if generated_answers and "qid" in generated_answers[0]:
        by_qid = {a["qid"]: a for a in generated_answers}
        missing = [q["qid"] for q in questions if q["qid"] not in by_qid]
        if missing:
            raise ValueError(f"생성 답변이 없는 질문: {missing[:5]} 등 {len(missing)}개")
        return [(q, by_qid[q["qid"]]) for q in questions]
    if len(questions) != len(generated_answers):
        raise ValueError(f"질문 {len(questions)}개, 답변 {len(generated_answers)}개로 수가 다름")
    for q, a in zip(questions, generated_answers):
        if "question" in a and a["question"] != q["question"]:
            raise ValueError(f"{q['qid']}: 질문 순서가 어긋남")
    return list(zip(questions, generated_answers))


def evaluate_answers(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]],
                     drug_names: list[str], patients_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """전체 질문셋의 답변 정확도·오연결을 집계.

    입력:
        questions: 평가 질문 리스트
        generated_answers: generate_answer 결과 리스트 ({"answer", ...}, qid가 있으면 qid로 매칭)
        drug_names: load_drug_names 결과
        patients_by_id: {patient_id: 환자 dict}
    출력: {"rows": [{"qid", "question_type", "generated_answer", "answer_match",
                     "answer_correct", "mislink_error"}, ...],
           "summary": {"n", "accuracy", "lenient_accuracy", "mislink_rate",
                       "mislink_rate_among_wrong", "by_question_type": {...}}}
    """
    rows = []
    for q, a in _pair(questions, generated_answers):
        pred = a["answer"]
        m = match_answer(pred, q["answer"], drug_names, q["question"])
        rows.append({
            "qid": q["qid"],
            "question_type": q["question_type"],
            "generated_answer": pred,
            "answer_match": m,
            "answer_correct": int(m == "exact"),
            "mislink_error": int(is_mislink_error(pred, q, patients_by_id[q["patient_id"]], drug_names)),
        })
    return {"rows": rows, "summary": summarize_answer_rows(rows)}


def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
    wrong = [r for r in rs if r["answer_match"] == "wrong"]
    return {
        "n": len(rs),
        "accuracy": round(mean(r["answer_correct"] for r in rs), 4),
        "lenient_accuracy": round(mean(r["answer_match"] != "wrong" for r in rs), 4),
        "mislink_rate": round(mean(r["mislink_error"] for r in rs), 4),
        "mislink_rate_among_wrong": round(mean(r["mislink_error"] for r in wrong), 4) if wrong else None,
    }


def summarize_answer_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    out = _stats(rows)
    out["by_question_type"] = {t: _stats(rs) for t, rs in sorted(by_type.items())}
    return out


def compute_mislink_error_rate(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]],
                               patients_by_id: dict[str, dict[str, Any]], drug_names: list[str]) -> float:
    """전체 질문 중 오연결 오류 비율 (0.0 ~ 1.0)."""
    pairs = _pair(questions, generated_answers)
    return mean(int(is_mislink_error(a["answer"], q, patients_by_id[q["patient_id"]], drug_names))
                for q, a in pairs)
