"""
검색(retrieval) 성능 평가 모듈.

data/evaluation/의 평가 질문(gold_rx_ids, gold_evidence_spans)을 정답으로 사용해서,
search.py가 찾은 Top-K 청크가 정답 근거를 포함하는지 평가한다.
이 모듈만 정답 JSON(data/gold/)과 정답 필드를 직접 읽는다 (CLAUDE.md 규칙).

판정 기준 (팀 공유용)
- 근거 span이 "검색됐다" = 같은 문서(document_id)의 검색 청크들 source_spans를 합친 구간이
  그 span을 [start, end) 전부 덮는다. 일부만 걸친 경우는 검색 안 된 것으로 본다.
  (Fixed-size가 문장 중간을 자르면 "암로디핀은 10" / "mg으로 증량" 처럼 값이 잘려서
   청크만 보고는 답할 수 없기 때문. 반대로 한 문장이 검색된 두 청크에 나뉘어 들어간 경우는
   LLM이 둘 다 보므로 덮인 것으로 인정한다.)
- 채점은 검색한 형식(narrative / table)의 근거만 사용한다 (docs/schemas.md 2장).
- 근거는 두 종류다 (2026-11-21).
  - 필수 근거(required_evidence_spans): 이 질문에 답하는 데 꼭 필요한 문장
    (정답 값 / 약 이름 / 이전·현재 관계 / 그 방문 날짜). 공식 지표는 이것을 기준으로 한다.
    · Recall@K: 정답 값 문장(roles에 value)을 하나라도 덮으면 1
    · 관계 완전성(relation_complete): 필수 근거를 전부 덮으면 1
    · 보조 지표: 날짜 제외 관계 완전성(relation_complete_no_date, 2026-11-27):
      날짜 역할만 가진 필수 근거(roles == ["date"])를 빼고 나머지(정답 값·약 이름·이전/현재 관계)를
      전부 덮으면 1. 처방 1건 = 청크 1개인 R0처럼 날짜 문장이 처방과 다른 청크(머리말)로 분리되는
      방법에서는, Top-K에 날짜 청크가 함께 검색되지 않으면 관계 완전성이 0이 된다 (함께 검색되면 1).
      이때 "처방 속성끼리의 관계는 지켰는가"를 따로 보기 위한 것이다. 모든 청킹 방법에 똑같이 계산하고,
      공식 지표는 여전히 relation_complete다 (보조 지표는 옆에 함께 보고한다).
      이 필드가 생기기 전의 결과 행(예: 파일럿 검색 결과)을 다시 집계하면 보조 지표는 None(미산출)으로 둔다.
    · 어려운 평가셋(hard): 필수 근거 중 flags 있는 문장이 하나라도 있으면
  - 처방 전체 근거(gold_evidence_spans): 정답 처방에 연결된 문장 전부. 참고 지표
    rx_evidence_complete와 혼입 판정(정답과 같은 위치 제외)에만 쓴다.
- 혼입: distractor 처방의 근거 span과 검색 청크가 "조금이라도" 겹치면 혼입으로 본다.
  (잘린 값이라도 LLM을 헷갈리게 할 수 있으므로 정답 판정보다 엄격하게 잡는다.)
  단, 정답 근거와 위치가 똑같은 span(예: "20mg에서 40mg으로 증량하였다"처럼
  이전·현재 값을 한 문장에 쓴 경우)은 피할 수 없으므로 혼입 판정에서 뺀다.
"""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean
from typing import Any, Callable, Iterable

FORMATS = ("narrative", "table")


# ---------------------------------------------------------------------------
# 구간(span) 계산 도우미
# ---------------------------------------------------------------------------

def doc_format(document_id: str) -> str:
    """'P001-narrative' -> 'narrative'."""
    fmt = document_id.rsplit("-", 1)[-1]
    if fmt not in FORMATS:
        raise ValueError(f"document_id 형식을 알 수 없음: {document_id!r}")
    return fmt


def _chunk_intervals(chunks: Iterable[dict[str, Any]], document_id: str) -> list[tuple[int, int]]:
    """같은 문서에 속한 청크들의 원문 구간 목록. source_spans가 없으면 start/end를 쓴다."""
    out = []
    for c in chunks:
        if c["document_id"] != document_id:
            continue
        spans = c.get("source_spans") or [{"start": c["start"], "end": c["end"]}]
        out.extend((s["start"], s["end"]) for s in spans)
    return out


def _is_covered(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    """[start, end)가 intervals의 합집합으로 빈틈없이 덮이는지."""
    pos = start
    for s, e in sorted(intervals):
        if s > pos:
            break
        pos = max(pos, e)
        if pos >= end:
            return True
    return pos >= end


def _overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(s < end and start < e for s, e in intervals)


def _gold_spans_for(question: dict[str, Any], fmt: str, which: str = "required") -> list[dict[str, Any]]:
    """채점에 쓸 근거 span (검색한 형식만).

    which="required": 질문별 필수 근거 (required_evidence_spans). Recall@K·관계 완전성·hard의 기준.
                      예전 질문 파일처럼 이 필드가 없으면 처방 전체 근거로 대신한다.
    which="rx"      : 처방 전체 근거 (gold_evidence_spans). 참고 지표(rx_evidence_complete)용.
    """
    key = "required_evidence_spans" if which == "required" and "required_evidence_spans" in question \
        else "gold_evidence_spans"
    spans = [s for s in question[key] if doc_format(s["document_id"]) == fmt]
    if not spans:
        raise ValueError(f"{question['qid']}: {fmt} 형식 근거가 없음")
    return spans


def _infer_format(chunks: list[dict[str, Any]], fmt: str | None) -> str:
    """fmt를 안 주면 검색 청크의 document_id에서 형식을 읽는다 (형식별로 따로 검색하므로 하나뿐)."""
    if fmt:
        return fmt
    fmts = {doc_format(c["document_id"]) for c in chunks}
    if len(fmts) != 1:
        raise ValueError(f"검색 형식을 정할 수 없음 (fmt 인자 필요): {sorted(fmts) or '청크 없음'}")
    return fmts.pop()


def load_rx_spans(record_spans: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """record_spans.jsonl -> {rx_id: [{"document_id", "start", "end"}, ...]}. 혼입 판정용."""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in record_spans:
        for s in doc["spans"]:
            out[s["rx_id"]].append({"document_id": doc["document_id"], "start": s["start"], "end": s["end"]})
    return dict(out)


# ---------------------------------------------------------------------------
# 질문 단위 지표
# ---------------------------------------------------------------------------

def is_chunk_relevant(chunk: dict[str, Any], gold_rx_ids: list[str], gold_evidence_spans: list[dict[str, int]]) -> bool:
    """청크 하나가 정답 근거 span 중 하나 이상을 통째로 담고 있는지 판단.

    입력:
        chunk: docs/schemas.md "청크" 스키마 dict
        gold_rx_ids: 평가 질문의 정답 처방 id 목록 (판정에는 쓰지 않음, 기존 인터페이스 유지)
        gold_evidence_spans: 평가 질문의 정답 근거 글자 구간 목록
    출력: 정답 근거 span 하나를 전부 포함하면 True, 아니면 False
    """
    for g in gold_evidence_spans:
        if _is_covered(g["start"], g["end"], _chunk_intervals([chunk], g["document_id"])):
            return True
    return False


def _covered_flags(retrieved_chunks: list[dict[str, Any]], gold: list[dict[str, Any]]) -> list[bool]:
    return [_is_covered(g["start"], g["end"], _chunk_intervals(retrieved_chunks, g["document_id"])) for g in gold]


def compute_recall_at_k(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any], k: int,
                        fmt: str | None = None) -> float:
    """Evidence Recall@K: Top-K 청크가 '정답 값 문장'(필수 근거 중 roles에 value가 있는 span)을
    하나라도 덮으면 1.0, 아니면 0.0. 날짜·약 이름 문장만 찾은 것은 정답을 찾은 것으로 보지 않는다
    (날짜 줄은 모든 처방이 공유하므로 그것만으로 맞았다고 하면 Recall이 부풀려진다).

    입력:
        retrieved_chunks: search.search()가 반환한 청크 리스트 (유사도 순)
        question: docs/schemas.md "평가 질문" 스키마 dict
        k: 평가할 Top-K 값 (configs/default.yaml의 top_k_candidates 중 하나)
        fmt: 검색한 형식 ("narrative"/"table"). 없으면 청크에서 추론
    출력: 1.0 또는 0.0 (질문 단위. 평균을 내면 Recall@K)
    """
    top = retrieved_chunks[:k]
    gold = _gold_spans_for(question, _infer_format(top, fmt))
    gold = [g for g in gold if "value" in g.get("roles", ["value"])]  # roles가 없는 예전 형식은 전부 value로 본다
    return 1.0 if any(_covered_flags(top, gold)) else 0.0


def compute_relation_completeness(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any],
                                  fmt: str | None = None, which: str = "required",
                                  exclude_date: bool = False) -> bool:
    """관계 완전성: 그 형식의 필수 근거 span(정답 값·약 이름·이전/현재 관계·날짜)이 검색 결과에 '전부' 덮이는지.

    입력:
        retrieved_chunks: 선택된 Top-K 청크
        question: 평가 질문 dict (required_evidence_spans 포함)
        fmt: 검색한 형식. 없으면 청크에서 추론
        which: "required"(기본, 필수 근거) 또는 "rx"(처방 전체 근거, 참고용)
        exclude_date: True면 날짜 역할만 가진 span(roles == ["date"])을 빼고 판정한다 (보조 지표).
                      날짜와 다른 역할을 함께 가진 span은 뺄 수 없으므로 남긴다.
    출력: 모든 근거 span이 덮이면 True, 하나라도 빠지면 False
    """
    gold = _gold_spans_for(question, _infer_format(retrieved_chunks, fmt), which)
    if exclude_date:
        gold = [g for g in gold if g.get("roles") != ["date"]]
        if not gold:  # 필수 근거에는 항상 정답 값 문장이 있어서 생기지 않지만, 빈 조건이 참이 되지 않게 막는다
            raise ValueError(f"{question['qid']}: 날짜를 빼면 남는 필수 근거가 없음")
    return all(_covered_flags(retrieved_chunks, gold))


def compute_distractor_contamination(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any],
                                     rx_spans: dict[str, list[dict[str, Any]]]) -> bool:
    """혼입: 검색 결과에 distractor 처방의 근거가 (조금이라도) 섞였는지.

    입력:
        retrieved_chunks: 선택된 Top-K 청크
        question: 평가 질문 dict (distractor_rx_ids 포함)
        rx_spans: load_rx_spans(record_spans) 결과. 청크에는 rx_id가 없으므로 위치로 판정한다
    출력: 섞였으면 True. distractor가 없는 질문은 항상 False
    """
    gold_pos = {(g["document_id"], g["start"], g["end"]) for g in question["gold_evidence_spans"]}
    for rid in question["distractor_rx_ids"]:
        for s in rx_spans.get(rid, []):
            if (s["document_id"], s["start"], s["end"]) in gold_pos:
                continue  # 정답과 같은 문장 -> 피할 수 없으므로 제외
            if _overlaps(s["start"], s["end"], _chunk_intervals(retrieved_chunks, s["document_id"])):
                return True
    return False


def compute_retrieved_context_token_count(retrieved_chunks: list[dict[str, Any]]) -> int:
    """검색 컨텍스트 토큰 수: 선택된 Top-K 청크의 token_count 합."""
    return sum(int(c["token_count"]) for c in retrieved_chunks)


def is_hard_question(question: dict[str, Any], fmt: str) -> bool:
    """어려운 평가셋 여부: 그 형식 '필수' 근거 중 hard가 하나라도 있으면 True (docs/schemas.md 2장).
    질문에 필요 없는 문장의 flags가 난이도에 끼어들지 않게 필수 근거만 본다."""
    return any(s["hard"] for s in _gold_spans_for(question, fmt))


# ---------------------------------------------------------------------------
# 전체 집계
# ---------------------------------------------------------------------------

def evaluate_retrieval(questions: list[dict[str, Any]],
                       search_fn: Callable[[dict[str, Any], int], list[dict[str, Any]]],
                       top_k_candidates: list[int],
                       fmt: str,
                       rx_spans: dict[str, list[dict[str, Any]]],
                       chunk_method: str) -> dict[str, Any]:
    """한 청킹 방법 × 한 형식에 대해 모든 질문의 검색 지표를 계산.

    입력:
        questions: 평가 질문 리스트
        search_fn: (질문 dict, top_k) -> 유사도 순 청크 리스트.
                   search.search를 감싸서 "그 환자·그 형식 문서"의 청크에서만 찾게 만든다.
                   질문 dict에서 정답 필드는 읽지 말고 question/patient_id만 쓸 것.
        top_k_candidates: 평가할 K 목록 (예: [1, 3, 5])
        fmt: "narrative" 또는 "table"
        rx_spans: load_rx_spans 결과
        chunk_method: 실행 설정값 그대로의 청킹 방법 이름 (예: "fixed_256", "rule_based").
                      청크에서 읽지 않는다. 검색 결과가 0개여도 행에 값이 남아야 하기 때문 (역할3과 합의).
    출력: {"rows": 질문×K 단위 결과 리스트 (results CSV 한 줄씩),
           각 행의 (qid, chunk_method, doc_format, k)가 생성 답변 파일과 짝을 맞추는 키다.
           retrieved_chunk_ids는 검색 순위 순서의 목록 (결과가 없으면 []). CSV로 쓸 때 ";"로 이어 붙인다.
           "summary": {K: {"all": 지표 평균, "hard": 어려운 평가셋 평균, "n", "n_hard"}}}
    """
    rows = []
    kmax = max(top_k_candidates)
    for q in questions:
        retrieved = search_fn(q, kmax)
        hard = is_hard_question(q, fmt)
        for k in sorted(top_k_candidates):
            top = retrieved[:k]
            other = {c["chunk_method"] for c in top} - {chunk_method}
            if other:
                raise ValueError(f"{q['qid']}: 검색 청크의 chunk_method {sorted(other)}가 실행 설정 {chunk_method!r}와 다름")
            rows.append({
                "qid": q["qid"],
                "patient_id": q["patient_id"],
                "question_type": q["question_type"],
                "chunk_method": chunk_method,
                "doc_format": fmt,
                "k": k,
                "hard": int(hard),
                "has_distractor": int(bool(q["distractor_rx_ids"])),
                "retrieved_chunk_ids": [c["chunk_id"] for c in top],
                "retrieved_token_count": compute_retrieved_context_token_count(top),
                "evidence_recall": int(compute_recall_at_k(top, q, k, fmt)),
                "relation_complete": int(compute_relation_completeness(top, q, fmt)),
                "relation_complete_no_date": int(compute_relation_completeness(top, q, fmt, exclude_date=True)),
                "rx_evidence_complete": int(compute_relation_completeness(top, q, fmt, which="rx")),
                "distractor_contamination": int(compute_distractor_contamination(top, q, rx_spans)),
            })
    return {"rows": rows, "summary": summarize_rows(rows)}


# 나중에 추가된 보조 지표: 예전 결과 행에는 없을 수 있다 (2026-11-27, 역할3 리뷰)
OPTIONAL_METRICS = ("relation_complete_no_date",)


def _optional_mean(rs: list[dict[str, Any]], key: str) -> float | None:
    """보조 지표 평균. 행 하나라도 값이 없으면(예전 결과) None으로 둔다.
    일부 행만으로 평균을 내면 공식 지표와 분모가 달라져 비교가 틀어지기 때문."""
    if not rs or any(r.get(key) is None for r in rs):
        return None
    return round(mean(r[key] for r in rs), 4)


def _metric_means(rs: list[dict[str, Any]]) -> dict[str, float | None]:
    """지표 평균. 혼입률은 distractor가 있는 질문만 분모로 쓴다 (없는 질문은 항상 0이라 희석됨).
    보조 지표(OPTIONAL_METRICS)는 값이 없는 예전 결과 행이 섞여 있으면 None (미산출)."""
    with_d = [r for r in rs if r["has_distractor"]]
    return {
        "evidence_recall": round(mean(r["evidence_recall"] for r in rs), 4),
        "relation_complete": round(mean(r["relation_complete"] for r in rs), 4),
        **{key: _optional_mean(rs, key) for key in OPTIONAL_METRICS},
        "rx_evidence_complete": round(mean(r["rx_evidence_complete"] for r in rs), 4),
        "distractor_contamination": round(mean(r["distractor_contamination"] for r in with_d), 4) if with_d else None,
        "retrieved_token_count": round(mean(r["retrieved_token_count"] for r in rs), 1),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """질문 단위 행을 K별 평균으로 묶는다. 어려운 평가셋은 따로 보고한다 (프로젝트 맥락 2장)."""
    by_k: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_k[r["k"]].append(r)
    out = {}
    for k, rs in sorted(by_k.items()):
        hard = [r for r in rs if r["hard"]]
        out[k] = {
            "n": len(rs), "n_hard": len(hard),
            "n_with_distractor": sum(r["has_distractor"] for r in rs),
            "all": _metric_means(rs),
            "hard": _metric_means(hard) if hard else None,
        }
    return out


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
