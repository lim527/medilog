"""
답변(answer) 품질 평가 모듈.

generate_answer.py가 생성한 답변을 data/evaluation/의 정답(answer 필드)과 비교해서
정확도와 오연결을 평가한다. 이 모듈만 정답 JSON과 정답 필드를 직접 읽는다 (CLAUDE.md 규칙).

채점 방식 (팀 공유용)
1. 정답 값의 종류(용량 / 복용 횟수 / 약 이름 / 복용 상태)를 보고, 생성 답변에서 "같은 종류"의 값만 뽑는다.
   예) 용량 질문이면 답변 속 횟수·약 이름은 무시하고 용량만 본다.
2. 뽑은 값은 normalize.py 함수(normalize_dose_unit, normalize_frequency, normalize_date)로
   정규화한 뒤 정답과 비교한다. (값을 "찾는" 정규식만 여기 두고, "바꾸는" 로직은 만들지 않는다)
3. 결과는 3단계로 매긴다.
   - exact   : 뽑은 값이 정답 하나뿐 -> answer_correct = 1
   - contains: "관계 서술 답변". 정답과 다른 시점 값을 함께 말함 (예: "160mg에서 80mg으로 줄었어요").
               이전→현재 관계를 설명한 답일 수 있어 오연결로 보지 않고 따로 집계한다.
               엄격 정확도(accuracy)에서는 오답, 관대 정확도(lenient_accuracy)에서는 정답.
   - wrong   : 정답 값이 없음 -> 0
   두 정확도를 함께 보고한다. 답변 생성 프롬프트는 "값만 짧게" 답하도록 하는 게 유리하다.
4. 약 이름 질문은 질문에 이미 나온 약 이름(예: "발사르탄 대신 지금 먹는 약?"의 발사르탄)을
   답변에서 따라 말해도 감점하지 않도록 뺀 뒤 비교한다.
5. 복용 상태(stop 유형, 정답 "중단" / "복용 중"): 답변을 중단 / 복용 중 / 모름 셋 중 하나로 판정한다
   (extract_status). 위에서부터 처음 맞는 규칙을 쓴다.
     ① 모름   : "확인할 수 없", "알 수 없", "판단하기 어렵" 등
     ② 복용 중: 중단을 부정하는 표현 ("중단되지 않았", "중단된 적 없", "끊으시면 안" 등)
     ③ 중단   : "중단", "끊", "멈추/멈췄", "그만", "종료", "처방하지 않", "더 이상 드시지" 등
     ④ 복용 중: "계속", "복용 중", "드시고 있", "유지", "드세요" 등
   "모름"은 오답이지만 abstained=1로 따로 센다 (기록만으로 답할 수 없을 때 멈춘 경우).
6. 오연결(mislink) (2026-11-21 재정의): 오답(wrong)이면서, 답한 값이 이 질문의
   distractor 처방(같은 약의 다른 시점 처방, 교체 전 약)의 값과 일치하면 1.
   - 환자의 아무 처방이 아니라 distractor로 좁힌 이유: 흔한 값(500mg, 1일 1회 등)이 다른 약과
     우연히 겹친 것을 오연결로 세지 않기 위해서다. 같은 약의 다른 시점 값을 답했다면
     "이전·현재 처방 관계를 놓쳤다"고 볼 수 있다.
   - 중단 질문에 "복용 중"이라고 답하면 오연결이다. 그 약을 계속 먹는다는 근거는 중단 전 처방
     (= distractor)밖에 없기 때문이다.
   - 교체 질문에 교체 전 약을 지금도 먹는다고 답하면 오연결이다.
   - 오연결률은 distractor가 있는 질문만 분모로 쓴다 (없으면 애초에 헷갈릴 처방이 없음).
   - mislink_confirmed: 위 조건 + 그 distractor 처방의 문장이 실제로 검색된 청크에 들어 있었음.
     검색 결과(retrieved_chunk_ids)와 청크 정보가 있을 때만 계산하고, 없으면 None.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from statistics import mean
from typing import Any

from src.evaluation.evaluate_retrieval import _chunk_intervals, _overlaps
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
# 복용 상태 판정 (모듈 설명 5번). 위에서부터 처음 맞는 규칙 하나만 쓴다.
_STATUS_UNKNOWN = re.compile(
    r"확인할 수 ?없|확인이 어렵|확인되지 않|알 수 ?없|판단할 수 ?없|판단하기 어렵|확실하지 않|모르겠"
    r"|단정하기 어렵|말씀드리기 어렵"
)
_STOP_NEG = re.compile(
    r"중단(?:하|되|시키)지 ?않|중단 ?안|중단(?:된|한|하신) 적(?:은|이)? ?없|중단 없이"
    r"|끊(?:지|으면|으시면) ?(?:않|마|안)|끊지 마"
    r"|멈추(?:지|시면|면) ?(?:않|마|안)|그만(?:두|드시|먹)(?:지|시면|면) ?(?:않|마|안)"
    r"|(?:중단|복용 중단)하(?:시)?면 ?안|(?:안 ?드시|안 ?먹으)면 ?안"
)
_STOP_FIND = re.compile(
    r"중단|끊|멈추|멈췄|멈춘|그만|종료|처방(?:하|되)지 ?않|처방(?:에서|이) 빠|빠졌"
    r"|복용하지 ?않|복용 ?안 ?하|드시지 ?않|안 ?드시|안 ?드셔|먹지 ?않|안 ?먹"
    r"|더 이상 (?:복용|드시|드실|먹)|(?:드시|드시면|먹으면|복용하시면|복용하면) ?안 ?됩"
)
_CONTINUE_FIND = re.compile(
    r"계속|복용 ?중|드시고 ?(?:있|계)|먹고 ?있|복용하고 ?(?:있|계)|유지|드셔야|드셔도|드세요|드시면 ?됩"
    r"|드시는 약|먹는 약|복용하는 약|복용하세요|먹어야"
)

STOP = "중단"
CONTINUE = "복용 중"
UNKNOWN = "모름"
STATUS_ANSWERS = (STOP, CONTINUE)


def extract_status(answer_text: str) -> str | None:
    """답변의 복용 상태를 중단 / 복용 중 / 모름 중 하나로 판정. 아무 표현도 없으면 None.

    판단 순서 (처음 맞는 것): 모름 → 중단 부정("중단되지 않았", → 복용 중) → 중단 → 복용 중.
    예) "중단되지 않았습니다" → 복용 중, "복용을 멈췄습니다" → 중단,
        "기록상 중단 여부를 확인할 수 없습니다" → 모름
    """
    text = unicodedata.normalize("NFKC", answer_text)
    if _STATUS_UNKNOWN.search(text):
        return UNKNOWN
    if _STOP_NEG.search(text):
        return CONTINUE
    if _STOP_FIND.search(text):
        return STOP
    if _CONTINUE_FIND.search(text):
        return CONTINUE
    return None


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
    출력: {"drug": [...], "dose": [...], "freq": [...], "date": [...],
           "status": "중단"|"복용 중"|"모름"|None, "stop": bool (status == "중단")}
          각 목록은 중복 없이 나온 순서대로, 정규화된 값.
    """
    text = unicodedata.normalize("NFKC", answer_text)  # 찾기 전에 ㎎ -> mg 등 (원문 보존 대상이 아닌 답변 문자열)
    uniq = lambda xs: list(dict.fromkeys(xs))
    return {
        "drug": uniq(_find_drugs(text, drug_names)) if drug_names else [],
        "dose": uniq(_safe(normalize_dose_unit, (m.group() for m in _DOSE_FIND.finditer(text)))),
        "freq": uniq(_safe(normalize_frequency, (m.group() for m in _FREQ_FIND.finditer(text)))),
        "date": uniq(_safe(normalize_date, (m.group() for m in _DATE_FIND.finditer(text)))),
        "status": (status := extract_status(text)),
        "stop": status == STOP,
    }


# ---------------------------------------------------------------------------
# 정답 판정
# ---------------------------------------------------------------------------

def answer_field(gold_answer: str, drug_names: list[str] | None = None) -> tuple[str, str]:
    """정답 문자열이 어떤 종류의 값인지와 정규화 값을 돌려준다: ("status"|"dose"|"freq"|"drug", 값).
    "status"는 복용 상태 질문(정답 "중단" 또는 "복용 중")."""
    if gold_answer in STATUS_ANSWERS:
        return "status", gold_answer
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
    if field == "status":
        if got["status"] != gold:
            return "wrong"
        # 중단이 정답인데 용량·횟수까지 말함 = 중단 전 처방 값을 같이 말한 것 -> 관계 서술 답변
        # 복용 중이 정답이면 현재 용량·횟수를 덧붙이는 것은 자연스러운 설명이라 exact로 둔다
        return "contains" if gold == STOP and (got["dose"] or got["freq"]) else "exact"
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


def _rx_values(rx: dict[str, Any]) -> dict[str, set[str]]:
    """처방 하나에서 나올 수 있는 값 (정규화)."""
    return {
        "drug": {rx["drug"]},
        "dose": set(_safe(normalize_dose_unit, [rx["dose"]])) if rx["dose"] else set(),
        "freq": set(_safe(normalize_frequency, [rx["freq"]])) if rx["freq"] else set(),
    }


def mislinked_rx_ids(predicted_answer: str, question: dict[str, Any], patient: dict[str, Any],
                     drug_names: list[str] | None = None) -> list[str]:
    """오연결 판정의 본체: 답변이 잘못 끌어다 쓴 것으로 보이는 distractor 처방 id 목록 (모듈 설명 6번).

    입력:
        predicted_answer: 생성 답변
        question: 평가 질문 dict (answer, question, distractor_rx_ids 포함)
        patient: data/gold/patients.jsonl의 그 환자 dict
        drug_names: load_drug_names 결과
    출력: 오연결이 아니면 빈 목록. 오답(wrong)이 아니면(정답·관계 서술 답변) 항상 빈 목록.
    """
    if not question["distractor_rx_ids"]:
        return []
    if match_answer(predicted_answer, question["answer"], drug_names, question["question"]) != "wrong":
        return []
    field, _ = answer_field(question["answer"], drug_names)
    got = extract_answer_fields(predicted_answer, drug_names)
    rx_by_id = {rx["rx_id"]: rx for v in patient["visits"] for rx in v["prescriptions"]}
    distractors = [rx_by_id[r] for r in question["distractor_rx_ids"]]

    if field == "status":
        # 중단이 정답인데 계속 먹는다고 답함 -> 근거가 될 수 있는 것은 중단 전 처방(distractor)뿐.
        # 용량·횟수를 말했으면 그 값과 맞는 처방만, 안 말했으면 distractor 전부를 원인 후보로 본다.
        if got["status"] != CONTINUE:
            return []
        said = set(got["dose"]) | set(got["freq"])
        hit = [d["rx_id"] for d in distractors if said & (_rx_values(d)["dose"] | _rx_values(d)["freq"])]
        return hit or [d["rx_id"] for d in distractors]
    if field == "drug":
        in_question = set(_find_drugs(unicodedata.normalize("NFKC", question["question"]), drug_names or []))
        named = set(got["drug"]) - in_question
        hit = [d["rx_id"] for d in distractors if named & _rx_values(d)["drug"]]
        if hit:
            return hit
        # 교체 전 약(질문에 나온 약)을 지금도 먹는다고 답함 ("발사르탄 계속 드시면 됩니다")
        if not named and got["status"] == CONTINUE:
            return [d["rx_id"] for d in distractors if d["drug"] in in_question]
        return []
    said = set(got[field])
    return [d["rx_id"] for d in distractors if said & _rx_values(d)[field]]


def is_mislink_error(predicted_answer: str, question: dict[str, Any], patient: dict[str, Any],
                     drug_names: list[str] | None = None) -> bool:
    """처방 오연결 오류: 오답(wrong)인데, 답한 값이 이 질문의 distractor 처방
    (같은 약의 다른 시점 처방, 교체 전 약) 값과 일치하는지. 자세한 기준은 모듈 설명 6번.

    입력:
        predicted_answer: 생성 답변
        question: 평가 질문 dict (answer, question, distractor_rx_ids 포함)
        patient: data/gold/patients.jsonl의 그 환자 dict
        drug_names: load_drug_names 결과
    출력: True/False. 관계 서술 답변(contains)과 distractor가 없는 질문은 항상 False.
    """
    return bool(mislinked_rx_ids(predicted_answer, question, patient, drug_names))


def is_mislink_confirmed(predicted_answer: str, question: dict[str, Any], patient: dict[str, Any],
                         retrieved_chunks: list[dict[str, Any]], rx_spans: dict[str, list[dict[str, Any]]],
                         drug_names: list[str] | None = None) -> bool:
    """오연결(확정): 오연결이면서, 원인으로 지목된 distractor 처방의 문장이 실제로 검색 청크에 들어 있었는지.
    "검색이 다른 시점 처방을 가져왔고, 모델이 그 값을 답했다"는 것을 위치로 확인한다.

    입력:
        retrieved_chunks: 그 답변을 만들 때 쓴 검색 청크 (docs/schemas.md 3장 청크 dict)
        rx_spans: evaluate_retrieval.load_rx_spans(record_spans) 결과
    출력: True/False
    """
    for rid in mislinked_rx_ids(predicted_answer, question, patient, drug_names):
        for s in rx_spans.get(rid, []):
            if _overlaps(s["start"], s["end"], _chunk_intervals(retrieved_chunks, s["document_id"])):
                return True
    return False


# ---------------------------------------------------------------------------
# 전체 집계
# ---------------------------------------------------------------------------

# 생성 답변 파일 한 줄을 구분하는 키 (역할3과 합의, 2026-11-21, docs/schemas.md 4장)
# 같은 질문이라도 청킹 방법·문서 형식·K에 따라 검색 결과와 답변이 달라지므로 qid 하나로는 구분이 안 된다.
CONDITION_KEYS = ("chunk_method", "doc_format", "k")
ANSWER_KEYS = ("qid",) + CONDITION_KEYS


def _condition(row: dict[str, Any]) -> tuple:
    return tuple(row[k] for k in CONDITION_KEYS)


def _pair(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]]):
    """질문과 생성 답변을 (qid, chunk_method, doc_format, k) 키로 짝짓는다.

    - 모든 답변 줄에 키 4개가 있어야 한다 (chunk_method는 청크에서 읽지 않고 실행 설정값을 적는다).
    - 같은 키가 두 번 나오면 에러 (예전처럼 조용히 덮어쓰지 않게).
    - 실험 조건(chunk_method, doc_format, k)마다 모든 질문의 답변이 있어야 한다. 빠지면 에러.
    - retrieved_chunk_ids는 검색 순위 순서의 목록이어야 한다 (결과가 없으면 빈 목록 []).
    출력: [(질문 dict, 답변 dict), ...]  조건 순서 → 질문 순서
    """
    q_by_id = {q["qid"]: q for q in questions}
    by_key: dict[tuple, dict[str, Any]] = {}
    for i, a in enumerate(generated_answers):
        missing = [k for k in ANSWER_KEYS if k not in a]
        if missing:
            raise ValueError(f"생성 답변 {i}번째 줄에 키가 없음: {missing} (필요한 키: {list(ANSWER_KEYS)})")
        if a["qid"] not in q_by_id:
            raise ValueError(f"생성 답변 {i}번째 줄: 질문 파일에 없는 qid {a['qid']!r}")
        ids = a.get("retrieved_chunk_ids")
        if ids is not None and not isinstance(ids, list):
            raise ValueError(f"{a['qid']}: retrieved_chunk_ids는 목록이어야 함 (결과가 없으면 [])")
        key = tuple(a[k] for k in ANSWER_KEYS)
        if key in by_key:
            raise ValueError(f"같은 키의 답변이 두 번 있음: {dict(zip(ANSWER_KEYS, key))}")
        by_key[key] = a

    conditions = list(dict.fromkeys(_condition(a) for a in generated_answers))
    pairs = []
    for cond in conditions:
        lacking = [q["qid"] for q in questions if (q["qid"],) + cond not in by_key]
        if lacking:
            raise ValueError(f"조건 {dict(zip(CONDITION_KEYS, cond))}에 답변이 없는 질문: "
                             f"{lacking[:5]} 등 {len(lacking)}개")
        pairs.extend((q, by_key[(q["qid"],) + cond]) for q in questions)
    return pairs


def _retrieved_chunks(answer: dict[str, Any], chunks_by_id: dict[str, dict[str, Any]] | None):
    """답변 행의 retrieved_chunk_ids(검색 순위 순서 목록)를 청크 dict 목록으로. 정보가 없으면 None."""
    ids = answer.get("retrieved_chunk_ids")
    if chunks_by_id is None or ids is None:
        return None
    return [chunks_by_id[i] for i in ids]


def evaluate_answers(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]],
                     drug_names: list[str], patients_by_id: dict[str, dict[str, Any]],
                     chunks_by_id: dict[str, dict[str, Any]] | None = None,
                     rx_spans: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """전체 질문셋의 답변 정확도·오연결을 실험 조건별로 집계.

    입력:
        questions: 평가 질문 리스트
        generated_answers: 생성 답변 파일(jsonl) 줄 목록. 한 줄 형식 (docs/schemas.md 4장):
            {"qid", "chunk_method", "doc_format", "k", "retrieved_chunk_ids": [...], "answer"}
        drug_names: load_drug_names 결과
        patients_by_id: {patient_id: 환자 dict}
        chunks_by_id: {chunk_id: 청크 dict}. rx_spans와 함께 주면 mislink_confirmed를 계산한다
        rx_spans: evaluate_retrieval.load_rx_spans(record_spans) 결과
    출력: {"rows": [{"qid", "chunk_method", "doc_format", "k", "question_type", "gold_answer",
                     "generated_answer", "answer_match", "answer_correct", "abstained",
                     "has_distractor", "mislink_error", "mislink_confirmed"}, ...],
           "summary": {"chunk_method|doc_format|k": {"n", "accuracy", ..., "by_question_type", "by_answer"}}}
          조건이 다르면 같은 질문이라도 다른 실험이므로, 요약은 조건별로만 낸다.
    """
    rows = []
    for q, a in _pair(questions, generated_answers):
        pred = a["answer"]
        patient = patients_by_id[q["patient_id"]]
        m = match_answer(pred, q["answer"], drug_names, q["question"])
        chunks = _retrieved_chunks(a, chunks_by_id)
        confirmed = None
        if chunks is not None and rx_spans is not None:
            confirmed = int(is_mislink_confirmed(pred, q, patient, chunks, rx_spans, drug_names))
        rows.append({
            "qid": q["qid"],
            "chunk_method": a["chunk_method"],
            "doc_format": a["doc_format"],
            "k": a["k"],
            "question_type": q["question_type"],
            "gold_answer": q["answer"],
            "generated_answer": pred,
            "answer_match": m,
            "answer_correct": int(m == "exact"),
            # 기록만으로 답할 수 없다고 멈춘 답 ("확인할 수 없습니다" 등). 오답이지만 따로 센다
            "abstained": int(extract_status(pred) == UNKNOWN),
            "has_distractor": int(bool(q["distractor_rx_ids"])),
            "mislink_error": int(is_mislink_error(pred, q, patient, drug_names)),
            "mislink_confirmed": confirmed,
        })
    return {"rows": rows, "summary": summarize_answer_rows(rows)}


def join_with_retrieval(retrieval_rows: list[dict[str, Any]],
                        answer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """검색 평가 행(evaluate_retrieval)과 답변 평가 행(evaluate_answers)을 (qid, chunk_method, doc_format, k)로
    합쳐 results CSV 한 줄씩을 만든다 (docs/schemas.md 4장). 짝이 없는 행이 있으면 에러."""
    by_key = {tuple(r[k] for k in ANSWER_KEYS): r for r in answer_rows}
    out, seen = [], set()
    for r in retrieval_rows:
        key = tuple(r[k] for k in ANSWER_KEYS)
        if key not in by_key:
            raise ValueError(f"답변 평가 결과가 없는 검색 결과: {dict(zip(ANSWER_KEYS, key))}")
        seen.add(key)
        out.append({**r, **{k: v for k, v in by_key[key].items() if k not in ANSWER_KEYS}})
    extra = set(by_key) - seen
    if extra:
        raise ValueError(f"검색 평가 결과가 없는 답변: {len(extra)}개 (예: {dict(zip(ANSWER_KEYS, next(iter(extra))))})")
    return out


def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
    """정확도는 전체 질문, 오연결률은 distractor가 있는 질문만 분모로 쓴다 (모듈 설명 6번)."""
    with_d = [r for r in rs if r["has_distractor"]]
    wrong_d = [r for r in with_d if r["answer_match"] == "wrong"]
    confirmed = [r for r in with_d if r.get("mislink_confirmed") is not None]
    return {
        "n": len(rs),
        "accuracy": round(mean(r["answer_correct"] for r in rs), 4),
        "lenient_accuracy": round(mean(r["answer_match"] != "wrong" for r in rs), 4),
        "abstain_rate": round(mean(r["abstained"] for r in rs), 4),
        "n_with_distractor": len(with_d),
        "mislink_rate": round(mean(r["mislink_error"] for r in with_d), 4) if with_d else None,
        "mislink_rate_among_wrong": round(mean(r["mislink_error"] for r in wrong_d), 4) if wrong_d else None,
        "mislink_confirmed_rate": round(mean(r["mislink_confirmed"] for r in confirmed), 4) if confirmed else None,
    }


def _summary_one(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """한 실험 조건의 요약: 전체·질문 유형별·정답별. stop 유형은 정답(중단/복용 중)별로도 따로 본다
    (한쪽으로만 찍는 모델은 유형 전체 정확도가 50% 근처로 나오고, 정답별로 보면 바로 드러난다)."""
    by_type: dict[str, list] = defaultdict(list)
    by_answer: dict[str, list] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
        if r["gold_answer"] in STATUS_ANSWERS:
            by_answer[r["gold_answer"]].append(r)
    out = _stats(rows)
    out["by_question_type"] = {t: _stats(rs) for t, rs in sorted(by_type.items())}
    out["by_answer"] = {a: _stats(rs) for a, rs in sorted(by_answer.items())}
    return out


def condition_name(row: dict[str, Any]) -> str:
    """요약 dict의 키: "rule_based|narrative|5" 형식."""
    return "|".join(str(v) for v in _condition(row))


def summarize_answer_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """실험 조건(chunk_method, doc_format, k)별 요약. {"rule_based|narrative|5": {...}, ...}"""
    by_cond: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cond[condition_name(r)].append(r)
    return {c: _summary_one(rs) for c, rs in by_cond.items()}


def compute_mislink_error_rate(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]],
                               patients_by_id: dict[str, dict[str, Any]], drug_names: list[str]) -> float | None:
    """오연결 오류 비율 (0.0 ~ 1.0). distractor가 있는 질문만 분모로 쓴다. 그런 질문이 없으면 None.
    generated_answers에는 한 실험 조건의 답변만 넣는다 (여러 조건이면 evaluate_answers의 조건별 요약을 쓸 것)."""
    if len({_condition(a) for a in generated_answers}) > 1:
        raise ValueError("실험 조건이 여러 개 섞여 있음. 조건별 요약은 evaluate_answers()의 summary를 쓸 것")
    pairs = [(q, a) for q, a in _pair(questions, generated_answers) if q["distractor_rx_ids"]]
    if not pairs:
        return None
    return mean(int(is_mislink_error(a["answer"], q, patients_by_id[q["patient_id"]], drug_names))
                for q, a in pairs)
