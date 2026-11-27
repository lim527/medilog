"""
평가용 질문(data/evaluation/) 생성 모듈.

가상 환자 정답 JSON(data/gold/patients.jsonl)과 정답 위치(data/gold/record_spans.jsonl)를 읽어서,
docs/schemas.md 2장 "평가 질문" 스키마에 맞는 질문을 만든다. LLM 없이 템플릿과 난수(seed)만 쓴다.

팀 결정 (docs/project_context.md 7절):
- 환자당 질문 3개. 질문 유형 비율은 환자별이 아니라 전체에서 맞춘다 (QUESTION_QUOTA).
- "지금" = 환자의 마지막 방문. 중단된 약은 "중단", 같은 계열로 교체된 경우 새 약이 현재 약이다.
- 정답(answer)은 normalize.py로 정규화한 값으로 저장한다.
- gold_evidence_spans에는 정답 처방의 근거 위치를 서술형·표형 문서 모두에서 전부 넣는다 (처방 전체 근거).
  항목마다 hard를 단다: 그 span의 flags가 비어 있지 않으면 true.
- required_evidence_spans에는 이 질문에 답하는 데 꼭 필요한 근거만 넣는다 (질문별 필수 근거, 2026-11-21).
  정답 값 문장 + 약 이름 문장 + 이전·현재 관계 문장 + 그 방문의 날짜. 검색 지표·hard 판정은 이것을 기준으로 한다.
- 복용 시점(식후 등)은 질문에 쓰지 않는다 (문서에 없을 수 있음).
- 용량 질문에는 단위(mg 등)를 쓰지 않는다. 정답이 mcg인 약도 있기 때문 (2026-11-21).

질문 유형 (question_type):
- current_dose : 마지막 방문 기준 현재 용량              answer 예: "10mg"
- dose_history : 용량이 바뀌기 전 용량                    answer 예: "20mg"
- frequency    : 마지막 방문 기준 하루 복용 횟수           answer 예: "2회/일", "필요시"
- stop         : 이 약을 지금도 먹는지 (중단 여부)          answer: "중단" 또는 "복용 중"
                 정답이 전부 "중단"이면 찍어도 맞히므로, 지금도 처방 중인 약을 같은 문장으로 묻는
                 "복용 중" 질문을 같은 수만큼 섞는다 (2026-11-21). 생성 단계에서는 "continue" 후보로 따로 센다.
- drug_switch  : 같은 계열로 바꾼 뒤 지금 먹는 약 이름       answer 예: "로사르탄"

200명 데이터 (2026-11-27):
- 질문 배분은 환자 분할(data/splits/patient_split.json)마다 따로 한다. train/val/test 각각이
  같은 유형 비율을 갖고, stop 질문의 "중단"·"복용 중" 수가 분할마다 같아진다.
  최종 비교는 test 30명 질문(90개)으로 하므로 test 안에서도 비율이 맞아야 하기 때문.
- 분할 파일이 없으면 전체 환자를 한 번에 배분한다 (예전 방식).
- hard 후보 우선 (2026-11-27): 유형별 개수는 그대로 두고, 같은 유형 안에서는 hard 후보(서술형 필수 근거에
  flags가 있는 후보)를 먼저 고른다. 무작위로만 고르면 test 30명에서 hard 질문이 2개뿐이라
  어려운 평가셋을 따로 보고할 수 없었기 때문. hard 판정은 질문 파일의 hard와 같은 기준이다.
  중단·교체 질문은 템플릿상 어려운 문장에 들어가지 않아 hard 후보가 없다. 복용 중 질문은 일부 있다
  (200명 기준 train 23 / val 2 / test 0). 템플릿 변경은 3주차 논의.

실행: python -m src.preprocess.generate_questions [--show P001]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from typing import Any

import yaml

from src.preprocess.generate_patients import ROOT, write_jsonl
from src.preprocess.normalize import normalize_dose_unit, normalize_frequency
from src.preprocess.render_records import _josa
from src.preprocess.split_dataset import SPLITS, load_splits

# ===== 역할2가 정한 설정 (바꾸려면 여기만 고친다) =====
QUESTIONS_PER_PATIENT = 3

# 30명(질문 90개) 기준 개수. 환자 수가 바뀌면 같은 비율로 자동 조정한다 (scale_quota).
# 분할(train 140 / val 30 / test 30)마다 따로 조정하므로 val·test는 이 숫자 그대로, train은 약 4.7배가 된다.
# 비율 조정 (2026-11-19): 환자가 실제로 더 궁금해할 "끊은 약" 질문을 늘리고 현재 용량 질문을 줄였다.
# 비율 조정 (2026-11-21): stop 정답 편향을 없애려고 "복용 중"(continue) 질문을 중단 질문과 같은 수로 넣고,
#   총 90개를 유지하기 위해 용량·횟수 질문을 줄였다.
# 약 교체(drug_switch) 10개는 예전 30명 기록에 교체가 10건뿐이어서 정한 수다. 200명 데이터에서는
#   모든 환자가 중단 또는 교체를 한 번 이상 가지므로 후보가 충분하지만, 비율은 그대로 유지한다 (2026-11-27).
# 키는 "후보 묶음" 이름이다. continue는 질문 파일에 question_type "stop"으로 저장된다 (QUESTION_TYPE_OF).
QUESTION_QUOTA = {
    "current_dose": 10,
    "dose_history": 12,
    "frequency": 10,
    "stop": 24,
    "continue": 24,
    "drug_switch": 10,
}

# 후보 묶음 -> 질문 파일의 question_type
QUESTION_TYPE_OF = {"continue": "stop"}

STOP_ANSWER = "중단"
CONTINUE_ANSWER = "복용 중"

# 후보가 부족해 못 채운 개수를 넘겨받는 순서
FALLBACK_ORDER = ["current_dose", "frequency", "dose_history", "stop", "continue", "drug_switch"]

# 환자 말투 질문 템플릿. {drug}, {pdrug}에 약 이름이 들어가고 조사는 _josa()가 고른다.
# 질문 문장에는 정답 값(용량 숫자, 날짜, 바꾼 약 이름)을 넣지 않는다.
# 용량 질문에 단위를 넣지 않는다 ("몇 mg"이라고 물으면 정답이 50mcg인 약에서 질문이 틀린 정보를 준다).
TEMPLATES = {
    "current_dose": [
        "{drug} 지금 한 번에 얼마나 먹어야 해요?",
        "{drug}(은)는 요즘 용량이 어떻게 돼요?",
        "제가 지금 먹는 {drug} 용량이 얼마예요?",
    ],
    "dose_history": [
        "{drug} 용량 바뀌기 전에는 얼마나 먹었어요?",
        "{drug} 원래 용량은 얼마였어요?",
        "{drug} 바꾸기 전 용량이 얼마였죠?",
    ],
    "frequency": [
        "{drug}(은)는 하루에 몇 번 먹어야 해요?",
        "{drug} 지금 하루 몇 번 먹는 거예요?",
        "요즘 {drug} 복용 횟수가 어떻게 돼요?",
    ],
    "stop": [
        "{drug} 아직 먹어야 해요?",
        "{drug}(은)는 지금도 계속 먹는 약이에요?",
        "{drug} 지금 먹고 있는 거 맞아요?",
    ],
    "drug_switch": [
        "{pdrug} 대신 지금 먹는 약이 뭐예요?",
        "{pdrug}에서 바꾼 약 이름이 뭐예요?",
        "{pdrug} 말고 지금은 무슨 약 먹어요?",
    ],
}
# "복용 중" 질문은 중단 질문과 똑같은 문장을 쓴다. 문장만 보고 정답을 짐작할 수 없게 하기 위해서다.
TEMPLATES["continue"] = TEMPLATES["stop"]

# 용량 질문 검사용: 질문 문장에 용량 단위가 들어가면 안 된다
_UNIT_IN_QUESTION = re.compile(r"\d|mg|mcg|μg|㎎|밀리그램|마이크로그램|그램|단위", re.IGNORECASE)


# ===== 처방 이력 정리 =====

def build_chains(patient: dict[str, Any]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """처방 id -> 처방 dict, 그리고 처방 id -> 같은 약 계보(첫 처방부터 이 처방까지의 rx_id 목록).

    입력: patient (data/gold/patients.jsonl 한 줄)
    출력: (rx_by_id, lineage). lineage는 previous_rx_id를 따라 거슬러 올라간 목록.
          drug_switch는 다른 약에서 넘어온 처방이라 같은 약 계보는 거기서 끊는다.
    """
    rx_by_id: dict[str, dict] = {}
    for v in patient["visits"]:
        for rx in v["prescriptions"]:
            rx_by_id[rx["rx_id"]] = {**rx, "visit_id": v["visit_id"], "date": v["date"]}
    lineage: dict[str, list[str]] = {}
    for rid, rx in rx_by_id.items():
        chain = [rid]
        cur = rx
        while cur["previous_rx_id"] and cur["status"] != "drug_switch":
            cur = rx_by_id[cur["previous_rx_id"]]
            chain.append(cur["rx_id"])
        lineage[rid] = list(reversed(chain))
    return rx_by_id, lineage


def active_at_last_visit(patient: dict[str, Any]) -> list[dict]:
    """마지막 방문에서 복용 중인 처방 목록 (stop 제외)."""
    return [rx for rx in patient["visits"][-1]["prescriptions"] if rx["status"] != "stop"]


# ===== 근거 위치 =====

def evidence_spans(rx_ids: list[str], spans_by_rx: dict[str, list[dict]]) -> list[dict]:
    """정답 처방들의 근거 위치를 서술형·표형 문서 모두에서 모아 반환.

    입력: rx_ids, spans_by_rx (rx_id -> [{document_id, start, end, flags, ...}, ...])
    출력: [{"document_id", "start", "end", "hard"}, ...]  (문서 id, 시작 위치 순)
    """
    out = []
    for rid in rx_ids:
        for s in spans_by_rx[rid]:
            out.append({"document_id": s["document_id"], "start": s["start"], "end": s["end"],
                        "hard": bool(s["flags"])})
    return sorted(out, key=lambda x: (x["document_id"], x["start"]))


def required_evidence_spans(pool: str, c: dict, spans_by_rx: dict, texts: dict,
                            date_spans: dict[tuple[str, str], dict]) -> list[dict]:
    """질문별 필수 근거: 이 질문에 답하는 데 꼭 필요한 문장만 형식별로 고른다.

    처방 전체 근거(gold_evidence_spans)에는 질문과 상관없는 문장도 들어간다
    (예: 이전 용량 질문인데 "1일 1회 복용은 그대로 유지한다."). 그래서 형식마다 아래를 모은다.
      - value   : 정답 값이 적힌 문장 (용량 / 횟수 표현 / 중단 문장 / 새 약 이름 / 복용 중인 약 문장)
      - drug    : value 문장에 약 이름이 없으면, 같은 처방에서 약 이름이 적힌 문장
      - relation: 이전 용량 질문이면 현재 용량 문장, 약 교체 질문이면 교체 전 약 이름 문장
                  (value 문장에 이미 같이 적혀 있으면 따로 넣지 않는다)
      - date    : 그 처방이 나온 방문의 날짜 (data/gold/record_spans.jsonl의 date_spans)

    입력: pool (후보 묶음 이름), c (후보 dict), spans_by_rx, texts,
          date_spans ({(document_id, visit_id): {"start", "end"}})
    출력: [{"document_id", "start", "end", "hard", "roles": [...]}, ...] (문서 id, 시작 위치 순)
          hard는 gold_evidence_spans와 같은 규칙 (문장 flags가 있으면 true, 날짜는 false).
    """
    rid = c["gold_rx_ids"][0]
    out: dict[tuple, dict] = {}

    def add(doc, start, end, role, flags=()):
        item = out.setdefault((doc, start, end), {"document_id": doc, "start": start, "end": end,
                                                   "hard": False, "roles": set()})
        item["hard"] = item["hard"] or bool(flags)
        item["roles"].add(role)

    for fmt in ("narrative", "table"):
        spans = sorted((s for s in spans_by_rx[rid] if s["document_id"].endswith(fmt)), key=lambda s: s["start"])
        if not spans:
            raise ValueError(f"{rid}: {fmt} 근거 없음")
        text = lambda s: texts[s["document_id"]][s["start"]:s["end"]]

        if pool in ("current_dose", "dose_history"):
            value = [s for s in spans if dose_in(text(s), c["answer"])]
        elif pool == "frequency":
            value = [s for s in spans if any(fe in text(s) for fe in s["freq_expr"])]
        elif pool == "drug_switch":
            value = [s for s in spans if c["drug"] in text(s)]
        elif pool == "continue":
            value = [s for s in spans if c["drug"] in text(s)] or spans
        else:  # stop: 중단 처방의 문장은 "○○은 중단하였다." 같은 짧은 문장이라 전부 필요
            value = spans
        if not value:
            raise ValueError(f"{rid} ({pool}): {fmt} 근거에서 정답 값 문장을 찾지 못함")
        for s in value:
            add(s["document_id"], s["start"], s["end"], "value", s["flags"])

        def need(word, role):
            """value 문장 어디에도 word가 없으면, 같은 처방의 다른 문장 중 word가 있는 첫 문장을 넣는다."""
            if any(word in text(s) for s in value):
                return
            for s in spans:
                if word in text(s):
                    add(s["document_id"], s["start"], s["end"], role, s["flags"])
                    return

        need(c["drug"], "drug")
        if pool == "dose_history" and not any(dose_in(text(s), c["cur_dose"]) for s in value):
            for s in spans:  # "이전에는 20mg 복용하였다." 같은 문장만으로는 무엇에서 무엇으로 바뀌었는지 모름
                if dose_in(text(s), c["cur_dose"]):
                    add(s["document_id"], s["start"], s["end"], "relation", s["flags"])
                    break
        if pool == "drug_switch":
            need(c["pdrug"], "relation")

        d = date_spans[(spans[0]["document_id"], spans[0]["visit_id"])]
        add(spans[0]["document_id"], d["start"], d["end"], "date")

    return [{**v, "roles": sorted(v["roles"])} for _, v in sorted(out.items())]


def span_text(rid: str, fmt: str, spans_by_rx: dict, texts: dict) -> str:
    """처방 rid의 특정 형식(narrative/table) 근거 문장들을 이어 붙인 문자열."""
    return " ".join(texts[s["document_id"]][s["start"]:s["end"]]
                    for s in spans_by_rx[rid] if s["document_id"].endswith(fmt))


_DOSE_IN_TEXT = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:mcg|mg|μg|㎎|g|U|밀리그램|마이크로그램|그램|단위)")


def dose_in(text: str, dose: str) -> bool:
    """원문 조각에 이 용량이 적혀 있는지 (표기 차이는 normalize_dose_unit으로 맞춰서 비교)."""
    want = normalize_dose_unit(dose)
    for m in _DOSE_IN_TEXT.finditer(text):
        try:
            if normalize_dose_unit(m.group(0)) == want:
                return True
        except ValueError:
            continue
    return False


def stated_in_both(rid: str, check, spans_by_rx: dict, texts: dict) -> bool:
    """정답 값이 서술형·표형 근거 문장 모두에 실제로 적혀 있는지."""
    return all(check(span_text(rid, fmt, spans_by_rx, texts)) for fmt in ("narrative", "table"))


# ===== 유형별 후보 만들기 =====

def candidates_for_patient(patient: dict, spans_by_rx: dict, texts: dict) -> dict[str, list[dict]]:
    """환자 한 명에서 만들 수 있는 질문 후보를 유형별로 모은다.

    출력: {question_type: [후보 dict, ...]}. 후보 dict에는 템플릿 값(drug/pdrug), answer,
          gold_rx_ids, distractor_rx_ids, 한 환자 안에서 같은 약을 두 번 묻지 않기 위한 key가 들어 있다.
    """
    rx_by_id, lineage = build_chains(patient)
    cands: dict[str, list[dict]] = defaultdict(list)

    def descendants(rid):  # rid를 계보에 포함하는 처방들 (자기 자신 포함)
        return [r for r in rx_by_id.values() if rid in lineage[r["rx_id"]]]

    # 1) 현재 용량 / 2) 현재 횟수: 마지막 방문 처방 기준
    for rx in active_at_last_visit(patient):
        rid = rx["rx_id"]
        older = [rx_by_id[r] for r in lineage[rid][:-1]]
        # 현재 값이 근거 문장(서술형·표형 모두)에 직접 적혀 있을 때만 출제한다
        if stated_in_both(rid, lambda t: dose_in(t, rx["dose"]), spans_by_rx, texts):
            cands["current_dose"].append({
                "drug": rx["drug"], "key": rx["drug_id"],
                "answer": normalize_dose_unit(rx["dose"]),
                "gold_rx_ids": [rid],
                # 같은 약의 과거 처방 중 용량이 다른 것 = 오답 유도
                "distractor_rx_ids": [o["rx_id"] for o in older if o["dose"] and o["dose"] != rx["dose"]],
            })
        if all(s["freq_expr"] for s in spans_by_rx[rid]):  # 렌더러가 기록한 횟수 표현이 모든 근거에 있음
            cands["frequency"].append({
                "drug": rx["drug"], "key": rx["drug_id"],
                "answer": normalize_frequency(rx["freq"]),
                "gold_rx_ids": [rid],
                "distractor_rx_ids": [o["rx_id"] for o in older if o["freq"] and o["freq"] != rx["freq"]],
            })

    # 3) 변경 전 용량: 용량 값이 정확히 한 번 바뀐 약만 (여러 번 바뀌면 "바뀌기 전"이 애매함)
    for v in patient["visits"]:
        for rx in v["prescriptions"]:
            if rx["status"] != "dose_change":
                continue
            rx = rx_by_id[rx["rx_id"]]  # 방문 날짜가 붙은 처방
            prev = rx_by_id[rx["previous_rx_id"]]
            if prev["dose"] == rx["dose"]:
                continue  # 횟수만 바뀐 경우
            full = sorted({r["rx_id"]: r for r in [rx_by_id[x] for x in lineage[rx["rx_id"]]]
                           + descendants(rx["rx_id"])}.values(), key=lambda r: r["date"])
            n_changes = sum(1 for a, b in zip(full, full[1:]) if a["dose"] and b["dose"] and a["dose"] != b["dose"])
            if n_changes != 1:
                continue
            # 변경 처방의 근거 문장에 이전 용량이 적혀 있어야 한다 ("20mg에서 40mg으로", "이전에는 20mg")
            if not stated_in_both(rx["rx_id"], lambda t: dose_in(t, prev["dose"]), spans_by_rx, texts):
                continue
            cands["dose_history"].append({
                "drug": rx["drug"], "key": rx["drug_id"],
                "answer": normalize_dose_unit(prev["dose"]),
                "cur_dose": rx["dose"],  # 필수 근거의 "관계" 문장(바뀐 뒤 용량)을 찾을 때 쓴다
                "gold_rx_ids": [rx["rx_id"]],
                # 바뀐 뒤 처방(현재 용량만 적힌 것) = 오답 유도
                "distractor_rx_ids": [r["rx_id"] for r in full if r["date"] > rx["date"]],
            })

    # 4) 중단
    for v in patient["visits"]:
        for rx in v["prescriptions"]:
            if rx["status"] == "stop":
                cands["stop"].append({
                    "drug": rx["drug"], "key": rx["drug_id"],
                    "answer": STOP_ANSWER,
                    "gold_rx_ids": [rx["rx_id"]],
                    # 중단 전까지 먹던 처방 = 오답 유도
                    "distractor_rx_ids": lineage[rx["rx_id"]][:-1],
                })

    # 4-1) 복용 중: 중단 질문과 같은 문장으로, 마지막 방문까지 계속 처방된 약을 묻는다.
    #      이번 방문에 처음 나온 약은 "지금도 계속 먹어요?"라는 질문이 어색해서 뺀다 (이전 방문부터 이어진 약만).
    #      같은 약의 이전 처방도 "복용 중"을 뒷받침하므로 오답 유도 처방은 없다.
    for rx in active_at_last_visit(patient):
        if len(lineage[rx["rx_id"]]) < 2:
            continue
        cands["continue"].append({
            "drug": rx["drug"], "key": rx["drug_id"],
            "answer": CONTINUE_ANSWER,
            "gold_rx_ids": [rx["rx_id"]],
            "distractor_rx_ids": [],
        })

    # 5) 교체: 새 약이 마지막 방문까지 계속 복용 중일 때만 ("지금" 기준)
    active_ids = {rx["rx_id"] for rx in active_at_last_visit(patient)}
    for v in patient["visits"]:
        for rx in v["prescriptions"]:
            if rx["status"] != "drug_switch":
                continue
            if not any(rx["rx_id"] in lineage[a] for a in active_ids):
                continue
            prev = rx_by_id[rx["previous_rx_id"]]
            cands["drug_switch"].append({
                # 바꾼 약 이름이 정답이라, 같은 환자의 다른 질문에 새 약 이름도 나오지 않게 두 약을 모두 key로 쓴다
                "drug": rx["drug"], "pdrug": prev["drug"], "key": prev["drug_id"], "also_key": rx["drug_id"],
                "answer": rx["drug"],
                "gold_rx_ids": [rx["rx_id"]],
                # 교체 전 약의 처방 = 오답 유도
                "distractor_rx_ids": lineage[prev["rx_id"]],
            })
    return cands


# ===== 전체 배분 =====

def scale_quota(n_patients: int) -> dict[str, int]:
    """QUESTION_QUOTA(30명 기준)를 환자 수에 맞게 조정. 합계는 n_patients * QUESTIONS_PER_PATIENT."""
    total = n_patients * QUESTIONS_PER_PATIENT
    base = sum(QUESTION_QUOTA.values())
    q = {t: (n * total) // base for t, n in QUESTION_QUOTA.items()}
    i = 0
    while sum(q.values()) < total:  # 나머지는 앞쪽 유형부터 1개씩
        q[FALLBACK_ORDER[i % len(FALLBACK_ORDER)]] += 1
        i += 1
    return q


def assign(all_cands: dict[str, dict[str, list[dict]]], quota: dict[str, int],
           rng: random.Random) -> dict[str, list[tuple[str, dict]]]:
    """환자당 3개, 유형별 개수(quota)를 최대한 맞추도록 질문을 고른다.

    - 후보가 적은 유형부터 고른다.
    - 각 단계에서 hard 후보(c["hard"])만 먼저 채우고, 남은 개수를 나머지 후보로 채운다 (2026-11-27).
    - 1차: 한 환자 안에서 같은 약(key)을 두 번 묻지 않는다.
    - 2차: 그래도 못 채우면 같은 약을 다른 유형으로 묻는 것까지 허용한다
           (복용 중인 약이 2개뿐인 환자가 있음). 같은 약·같은 유형은 끝까지 금지.
    - 고르는 순서: 그 유형을 덜 받은 환자 → 남은 칸이 많은 환자 → 다른 선택지가 적은 환자.
    - 그래도 못 채운 개수는 FALLBACK_ORDER 순서로 다른 유형에 넘긴다.
    출력: {patient_id: [(question_type, 후보), ...]}
    """
    chosen: dict[str, list[tuple[str, dict]]] = {pid: [] for pid in all_cands}
    remaining = dict(quota)

    def free(pid):
        return QUESTIONS_PER_PATIENT - len(chosen[pid])

    def options(pid, t, strict, hard_only=False):
        def keys(c):
            return {c["key"], c.get("also_key")} - {None}
        used_keys = set().union(*(keys(c) for _, c in chosen[pid])) if chosen[pid] else set()
        used_pairs = {(tt, c["key"]) for tt, c in chosen[pid]}
        return [c for c in all_cands[pid].get(t, [])
                if (t, c["key"]) not in used_pairs and (not strict or not (keys(c) & used_keys))
                and (not hard_only or c.get("hard"))]

    def fill(t, strict, hard_only=False):
        while remaining[t] > 0:
            pids = [p for p in all_cands if free(p) > 0 and options(p, t, strict, hard_only)]
            if not pids:
                return
            rng.shuffle(pids)
            pids.sort(key=lambda p: (sum(1 for tt, _ in chosen[p] if tt == t), -free(p),
                                     sum(len(options(p, x, strict)) for x in quota)))
            p = pids[0]
            chosen[p].append((t, rng.choice(options(p, t, strict, hard_only))))
            remaining[t] -= 1

    order = sorted(quota, key=lambda t: sum(len(c.get(t, [])) for c in all_cands.values()))
    for strict in (True, False):
        for hard_only in (True, False):  # hard 후보 먼저, 그다음 나머지 후보
            for t in order:
                fill(t, strict, hard_only)

    short = sum(remaining.values())
    if short:
        print(f"[알림] 후보 부족: {', '.join(f'{t} {n}개' for t, n in remaining.items() if n)} → 다른 유형으로 대체")
        remaining = {t: 0 for t in remaining}
        for t in FALLBACK_ORDER:
            remaining[t] = short
            fill(t, strict=False)
            short, remaining[t] = remaining[t], 0
            if short == 0:
                break

    # stop 정답 균형 (2026-11-27): 후보 부족 대체로 "중단"과 "복용 중" 수가 어긋나면,
    # 많은 쪽 질문을 하나 빼고 그 자리를 용량·횟수·교체 질문으로 채운다. 같아질 때까지 반복.
    others = [t for t in FALLBACK_ORDER if t not in ("stop", "continue")]
    while True:
        n = Counter(t for items in chosen.values() for t, _ in items)
        if n["stop"] == n["continue"]:
            break
        big = "stop" if n["stop"] > n["continue"] else "continue"
        pids = sorted(p for p in chosen if any(t == big for t, _ in chosen[p]))
        rng.shuffle(pids)
        for p in pids:
            removed = next(x for x in chosen[p] if x[0] == big)
            chosen[p].remove(removed)
            for t in others:
                if options(p, t, strict=False):
                    chosen[p].append((t, rng.choice(options(p, t, strict=False))))
                    break
            else:
                chosen[p].append(removed)  # 이 환자는 다른 유형으로 못 채움 → 되돌리고 다음 환자
                continue
            print(f"[알림] stop 정답 균형: {p}의 {big} 질문 1개를 {t} 질문으로 바꿈")
            break
        else:
            raise ValueError(f"stop 정답 균형을 맞출 수 없음 (중단 {n['stop']}, 복용 중 {n['continue']})")
    return chosen


def make_question(pid: str, idx: int, t: str, c: dict, spans_by_rx: dict, texts: dict,
                  date_spans: dict, rng: random.Random) -> dict:
    """후보 하나를 docs/schemas.md 2장 형식의 질문 dict로 바꾼다. t는 후보 묶음 이름."""
    text = _josa(rng.choice(TEMPLATES[t]).format(drug=c["drug"], pdrug=c.get("pdrug", "")))
    return {
        "qid": f"{pid}-Q{idx}",
        "patient_id": pid,
        "question": text,
        "question_type": QUESTION_TYPE_OF.get(t, t),
        "answer": c["answer"],
        "gold_rx_ids": c["gold_rx_ids"],
        "gold_evidence_spans": evidence_spans(c["gold_rx_ids"], spans_by_rx),
        "required_evidence_spans": required_evidence_spans(t, c, spans_by_rx, texts, date_spans),
        "distractor_rx_ids": c["distractor_rx_ids"],
    }


def generate_questions(patients: list[dict], record_spans: list[dict], records: list[dict],
                       seed: int, splits: dict[str, list[str]] | None = None) -> list[dict]:
    """전체 환자에 대해 질문을 만든다. 같은 입력·seed면 결과가 항상 같다.

    splits({"train": [...], "val": [...], "test": [...]})를 주면 분할마다 따로 배분해서,
    각 분할이 같은 유형 비율과 stop 정답 균형을 갖게 한다. 없으면 전체를 한 번에 배분한다.
    """
    rng = random.Random(seed)
    texts = {r["document_id"]: r["text"] for r in records}
    spans_by_rx: dict[str, list[dict]] = defaultdict(list)
    date_spans: dict[tuple[str, str], dict] = {}
    for doc in record_spans:
        for s in doc["spans"]:
            spans_by_rx[s["rx_id"]].append({**s, "document_id": doc["document_id"]})
        for d in doc["date_spans"]:
            date_spans[(doc["document_id"], d["visit_id"])] = d

    all_cands = {p["patient_id"]: candidates_for_patient(p, spans_by_rx, texts) for p in patients}
    # hard 후보 표시: 서술형 필수 근거 중 flags 있는 문장이 하나라도 있으면 hard (질문 파일의 hard와 같은 기준)
    for cands in all_cands.values():
        for t, lst in cands.items():
            for c in lst:
                c["hard"] = any(s["hard"] for s in required_evidence_spans(t, c, spans_by_rx, texts, date_spans)
                                if s["document_id"].endswith("narrative"))
    if splits is None:
        groups = [list(all_cands)]
    else:
        missing = set(all_cands) - {pid for ids in splits.values() for pid in ids}
        if missing:
            raise ValueError(f"분할 파일에 없는 환자: {sorted(missing)[:5]} (split_dataset.py로 분할을 다시 만들 것)")
        groups = [[pid for pid in splits[name] if pid in all_cands] for name in SPLITS]
    chosen: dict[str, list[tuple[str, dict]]] = {}
    for ids in groups:  # 분할 순서(train → val → test)대로 같은 rng를 이어 쓴다
        chosen.update(assign({pid: all_cands[pid] for pid in ids}, scale_quota(len(ids)), rng))

    questions = []
    type_order = list(QUESTION_QUOTA)
    for p in patients:
        pid = p["patient_id"]
        items = sorted(chosen[pid], key=lambda x: type_order.index(x[0]))
        for i, (t, c) in enumerate(items, start=1):
            questions.append(make_question(pid, i, t, c, spans_by_rx, texts, date_spans, rng))
    return questions


# ===== 검사 =====

def validate_questions(questions: list[dict], patients: list[dict], records: list[dict],
                       splits: dict[str, list[str]] | None = None) -> None:
    """생성한 질문이 팀 규칙을 지키는지 검사. 하나라도 어기면 ValueError.
    splits를 주면 분할마다 stop 정답("중단"·"복용 중") 수가 같은지도 본다."""
    errors = []
    texts = {r["document_id"]: r["text"] for r in records}
    per_patient = Counter(q["patient_id"] for q in questions)
    for p in patients:
        if per_patient[p["patient_id"]] != QUESTIONS_PER_PATIENT:
            errors.append(f"{p['patient_id']}: 질문 {per_patient[p['patient_id']]}개")
    for q in questions:
        qid = q["qid"]
        docs = {s["document_id"].rsplit("-", 1)[1] for s in q["gold_evidence_spans"]}
        if docs != {"narrative", "table"}:
            errors.append(f"{qid}: 서술형·표형 근거가 모두 있어야 함 ({docs})")
        for s in q["gold_evidence_spans"] + q["required_evidence_spans"]:
            if not texts[s["document_id"]][s["start"]:s["end"]].strip():
                errors.append(f"{qid}: 빈 근거 위치 {s}")
        # 필수 근거: 형식마다 정답 값 문장과 날짜가 있어야 하고, 날짜 외에는 처방 전체 근거 안에 있어야 한다
        full = {(s["document_id"], s["start"], s["end"]) for s in q["gold_evidence_spans"]}
        for fmt in ("narrative", "table"):
            req = [s for s in q["required_evidence_spans"] if s["document_id"].endswith(fmt)]
            roles = {r for s in req for r in s["roles"]}
            if not {"value", "date"} <= roles:
                errors.append(f"{qid}: {fmt} 필수 근거에 정답 값·날짜가 모두 있어야 함 ({sorted(roles)})")
            for s in req:
                if s["roles"] != ["date"] and (s["document_id"], s["start"], s["end"]) not in full:
                    errors.append(f"{qid}: 필수 근거가 처방 전체 근거 밖에 있음 {s}")
        if q["answer"] not in (STOP_ANSWER, CONTINUE_ANSWER) and q["answer"] in q["question"]:
            errors.append(f"{qid}: 질문에 정답 노출")
        if q["question_type"] in ("current_dose", "dose_history"):
            if normalize_dose_unit(q["answer"]) != q["answer"]:
                errors.append(f"{qid}: 용량 정답 정규화 안 됨")
            if _UNIT_IN_QUESTION.search(q["question"]):
                errors.append(f"{qid}: 용량 질문에 단위·숫자가 들어감 ({q['question']})")
        if q["question_type"] == "frequency" and normalize_frequency(q["answer"]) != q["answer"]:
            errors.append(f"{qid}: 횟수 정답 정규화 안 됨")
        if q["question_type"] == "stop" and q["answer"] not in (STOP_ANSWER, CONTINUE_ANSWER):
            errors.append(f"{qid}: stop 질문 정답은 '{STOP_ANSWER}' 또는 '{CONTINUE_ANSWER}'")
        if set(q["gold_rx_ids"]) & set(q["distractor_rx_ids"]):
            errors.append(f"{qid}: 정답 처방과 오답 처방이 겹침")
    stop_answers = Counter(q["answer"] for q in questions if q["question_type"] == "stop")
    if stop_answers and len(stop_answers) < 2:
        errors.append(f"stop 질문 정답이 한 종류뿐 ({dict(stop_answers)}) — 찍어도 맞히는 유형이 됨")
    groups = {"전체": None} if splits is None else {name: set(splits[name]) for name in SPLITS}
    for name, ids in groups.items():
        c = Counter(q["answer"] for q in questions
                    if q["question_type"] == "stop" and (ids is None or q["patient_id"] in ids))
        if c[STOP_ANSWER] != c[CONTINUE_ANSWER]:
            errors.append(f"{name}: stop 정답 수가 다름 ({STOP_ANSWER} {c[STOP_ANSWER]}, {CONTINUE_ANSWER} {c[CONTINUE_ANSWER]})")
    if errors:
        raise ValueError("질문 검사 실패:\n" + "\n".join(errors))


def summarize(questions: list[dict], splits: dict[str, list[str]] | None = None) -> str:
    """유형별 개수와 hard 개수 요약. splits를 주면 분할별 유형 수도 보여 준다."""
    lines = [f"질문 {len(questions)}개"]
    type_names = list(dict.fromkeys(QUESTION_TYPE_OF.get(t, t) for t in QUESTION_QUOTA))
    by_type = Counter(q["question_type"] for q in questions)
    lines.append("유형별: " + ", ".join(f"{t}={by_type[t]}" for t in type_names))
    for name in (SPLITS if splits else []):
        ids = set(splits[name])
        sub = [q for q in questions if q["patient_id"] in ids]
        c = Counter(q["question_type"] for q in sub)
        a = Counter(q["answer"] for q in sub if q["question_type"] == "stop")
        hard = sum(1 for q in sub
                   if any(s["hard"] for s in q["required_evidence_spans"] if s["document_id"].endswith("narrative")))
        lines.append(f"  {name} ({len(ids)}명, {len(sub)}개): " + ", ".join(f"{t}={c[t]}" for t in type_names)
                     + f" / stop 정답 {STOP_ANSWER}={a[STOP_ANSWER]}, {CONTINUE_ANSWER}={a[CONTINUE_ANSWER]}"
                     + f" / 서술형 hard={hard}")
    stop_answers = Counter(q["answer"] for q in questions if q["question_type"] == "stop")
    lines.append("stop 정답: " + ", ".join(f"{a}={n}" for a, n in stop_answers.items()))
    for fmt in ("narrative", "table"):
        hard = sum(1 for q in questions
                   if any(s["hard"] for s in q["required_evidence_spans"] if s["document_id"].endswith(fmt)))
        hard_full = sum(1 for q in questions
                        if any(s["hard"] for s in q["gold_evidence_spans"] if s["document_id"].endswith(fmt)))
        lines.append(f"{fmt} 어려운 평가셋(필수 근거 중 hard 1개 이상): {hard}개 (처방 전체 근거 기준이면 {hard_full}개)")
    multi = sum(1 for q in questions
                if sum(1 for s in q["required_evidence_spans"]
                       if s["document_id"].endswith("narrative") and s["roles"] != ["date"]) > 1)
    lines.append(f"서술형 필수 근거가 (날짜 빼고) 2문장 이상인 질문: {multi}개")
    dropped = sum(len([s for s in q["gold_evidence_spans"]]) - len(
        [s for s in q["required_evidence_spans"] if s["roles"] != ["date"]]) for q in questions)
    lines.append(f"처방 전체 근거 중 필수 근거에서 빠진 문장: 총 {dropped}개")
    lines.append(f"오답 유도 처방이 없는 질문: {sum(1 for q in questions if not q['distractor_rx_ids'])}개")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="평가 질문 생성")
    parser.add_argument("--show", metavar="PATIENT_ID", action="append", default=[],
                        help="이 환자의 질문과 근거 문장을 출력 (여러 번 지정 가능)")
    args = parser.parse_args()

    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]

    def read(key):
        with open(ROOT / paths[key], encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    patients, record_spans, records = read("patients"), read("record_spans"), read("records")
    # 환자 분할: 모든 작업자가 같은 분할 파일을 쓴다 (CLAUDE.md). 없으면 전체를 한 번에 배분.
    try:
        splits = load_splits(ROOT / paths["splits_dir"])
    except FileNotFoundError:
        print("[알림] 분할 파일이 없어 전체 환자를 한 번에 배분합니다")
        splits = None
    questions = generate_questions(patients, record_spans, records, cfg["seed"], splits)
    validate_questions(questions, patients, records, splits)
    write_jsonl(ROOT / paths["questions"], questions)
    print(f"저장: {paths['questions']} (검사 통과)\n")
    print(summarize(questions, splits))

    texts = {r["document_id"]: r["text"] for r in records}
    for q in questions:
        if q["patient_id"] in args.show:
            print(f"\n[{q['qid']}] ({q['question_type']}) {q['question']}  →  {q['answer']}")
            req = {(s["document_id"], s["start"], s["end"]): s["roles"] for s in q["required_evidence_spans"]}
            shown = set()
            for s in sorted(q["gold_evidence_spans"] + q["required_evidence_spans"],
                            key=lambda s: (s["document_id"], s["start"])):
                pos = (s["document_id"], s["start"], s["end"])
                if pos in shown:
                    continue
                shown.add(pos)
                mark = " (hard)" if s["hard"] else ""
                need = f" [필수: {','.join(req[pos])}]" if pos in req else ""
                print(f"   {s['document_id']}{mark}{need}: {texts[s['document_id']][s['start']:s['end']]!r}")


if __name__ == "__main__":
    main()
