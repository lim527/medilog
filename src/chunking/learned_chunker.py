"""
학습 기반 청킹 (A안): KLUE-RoBERTa 경계 분류 모델의 경계 확률로 문서를 청크로 나눈다.

A안은 2026-11-18에 확정됐다 (docs/project_context.md 2장).

처리 순서 (두 단계로 나눠 둔다):
    1. 경계 확률 구하기 (predict_gap_probs): 모델이 필요한 단계
       - 원문을 공통 문장 분리 함수(src/chunking/sentence_splitter.py)로 나눈다 (라벨 생성·학습과 같은 함수)
       - 이웃한 두 문장 사이(틈)마다 입력을 만들고(src/models/boundary_inputs.py, 학습과 같은 함수)
         "경계일 확률"(label 1의 softmax 확률)을 구한다
    2. 확률 → 청크 (chunks_from_probs): 모델 없이 도는 순수 함수
       - 확률 >= threshold인 틈에서 나눈다
       - max_chunk_tokens가 있으면(A3), 그보다 긴 청크는 그 안에서 확률이 가장 높은 틈에서 다시 나눈다
         (모든 청크가 한도 안에 들거나 문장 하나만 남을 때까지 반복)
       - 문장 하나가 한도보다 길면 그대로 둔다 (문장 중간은 자르지 않는다: 처방 관계 보존)
    A3 튜닝(Validation)은 1단계 확률을 한 번만 구해 두고 2단계만 (임계값 × 최대 크기) 조합마다 다시 돌린다.

버전별 추론 설정 (configs/default.yaml boundary_model):
    - learned_a0 / a1 / a2 (+ Ablation): default_threshold, 최대 크기 제한 없음
    - learned_a3: threshold, max_chunk_tokens (Validation에서 고른 값. Test를 본 뒤에는 바꾸지 않는다)

입력은 data/synthetic/records.jsonl의 text(원문)뿐이다. 정답 파일(data/gold/)은 읽지 않는다.
청크 토큰 수·최대 크기는 모든 청킹 방법 공통 토크나이저(KURE-v1, chunking.tokenizer) 기준이다
(경계 모델의 KLUE 토크나이저가 아님 → Fixed·R0와 같은 기준으로 비교).

체크포인트: {paths.boundary_models_dir}/{모델 이름}/ 에 transformers save_pretrained 형식
(AutoModelForSequenceClassification, num_labels=2, label 1 = 경계)과 토크나이저를 함께 저장한다.
A3는 기반 모델(boundary_inputs.A3_BASE, 현재 learned_a0)을 그대로 쓴다. 체크포인트는 results/ 아래라 Git에 올라가지 않는다.

출력은 docs/schemas.md 3장 청크 형식, chunk_method는 방법 이름 그대로(learned_a0 등)다.
청크 text는 원문의 연속 구간 그대로다 (source_spans 1개).

실행 (저장소 최상위 폴더에서, 체크포인트가 있어야 함):
    python -m src.chunking.learned_chunker --method learned_a0
    → 형식별 청크 수·토큰 수 출력
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import yaml

from src.chunking.fixed_chunker import extract_dates, extract_drug_names, load_tokenizer
from src.chunking.sentence_splitter import DEFAULT_BACKEND, split_sentence_spans
from src.models.boundary_inputs import build_gap_inputs, encode_pairs, parse_variant

PROJECT_ROOT = Path(__file__).resolve().parents[2]

Span = tuple[int, int]
TokenCounter = Callable[[str], int]


class GapScorer(Protocol):
    """(text_a, text_b) 쌍 목록 → 경계 확률 목록. 테스트에서는 가짜 객체를 넣을 수 있다."""

    def predict_proba(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


# ===== 설정 =====

def load_config() -> dict[str, Any]:
    with (PROJECT_ROOT / "configs" / "default.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_inference_settings(method: str, config: dict[str, Any]) -> tuple[float, int | None]:
    """방법 이름 → (임계값, 최대 청크 토큰 수). 최대 크기 None = 제한 없음."""
    bm = config["boundary_model"]
    if parse_variant(method).tuned_inference:
        # max_chunk_tokens가 null이면 A3도 크기 제한 없음 (A3 튜닝에서 "제한 없음"이 뽑힐 수 있다)
        max_tokens = bm["max_chunk_tokens"]
        return float(bm["threshold"]), (None if max_tokens is None else int(max_tokens))
    return float(bm["default_threshold"]), None


def checkpoint_dir(method: str, config: dict[str, Any]) -> Path:
    """방법 이름 → 체크포인트 폴더 (A3는 기반 모델 폴더, 현재 learned_a0)."""
    return PROJECT_ROOT / config["paths"]["boundary_models_dir"] / parse_variant(method).model_name


# ===== 1단계: 모델 → 틈별 경계 확률 =====

def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BoundaryModel:
    """저장된 경계 분류 체크포인트를 감싼 추론 객체 (GapScorer)."""

    def __init__(self, path: str | Path, max_length: int = 256, batch_size: int = 64,
                 device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(
                f"경계 모델 체크포인트가 없습니다: {path}\n"
                "src/models/train_boundary.py로 먼저 학습해 주세요."
            )

        self.device = device or _pick_device()
        if self.device == "cpu" and sys.platform == "darwin":
            # macOS에서 faiss를 불러온 프로세스(build_indexes 등)가 torch를 CPU 멀티스레드로 돌리면
            # OpenMP 라이브러리 충돌로 세그폴트가 난다 (2026-12-01 재현). 스레드 1개면 안전하다.
            torch.set_num_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        if self.model.config.num_labels != 2:
            raise ValueError(f"이진 분류 체크포인트가 아닙니다 (num_labels={self.model.config.num_labels})")
        self.max_length = max_length
        self.batch_size = batch_size
        self._torch = torch

    def predict_proba(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        torch = self._torch
        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i: i + self.batch_size]
                enc = encode_pairs(self.tokenizer, batch, self.max_length).to(self.device)
                logits = self.model(**enc).logits
                probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
        return probs


def load_boundary_model(method: str, config: dict[str, Any] | None = None,
                        device: str | None = None) -> BoundaryModel:
    """방법 이름에 맞는 체크포인트를 불러온다 (A3 → 기반 모델 체크포인트, 현재 learned_a0). device 생략 시 cuda > mps > cpu."""
    config = config if config is not None else load_config()
    bm = config["boundary_model"]
    return BoundaryModel(
        checkpoint_dir(method, config),
        max_length=bm["max_length"],
        batch_size=bm["inference_batch_size"],
        device=device,
    )


def predict_gap_probs(
    scorer: GapScorer,
    document_text: str,
    method: str,
    config: dict[str, Any],
    spans: list[Span] | None = None,
) -> tuple[list[Span], list[float]]:
    """원문 → (문장 위치 목록, 틈별 경계 확률 목록). 확률 수 = 문장 수 - 1."""
    if spans is None:
        backend = config["chunking"].get("sentence_splitter", DEFAULT_BACKEND)
        spans = split_sentence_spans(document_text, backend=backend)

    pairs = build_gap_inputs(
        [document_text[s:e] for s, e in spans],
        parse_variant(method).features,
        context_sentences=config["boundary_model"]["context_sentences"],
    )
    probs = scorer.predict_proba(pairs) if pairs else []
    if len(probs) != len(pairs):
        raise ValueError(f"경계 확률 수({len(probs)})가 틈 수({len(pairs)})와 다릅니다.")
    return spans, [float(p) for p in probs]


# ===== 2단계: 확률 → 청크 (모델 없이 도는 순수 함수) =====

def _validate_inputs(document_text: str, spans: list[Span], probs: list[float], threshold: float,
                     max_chunk_tokens: int | None) -> None:
    # 모든 문장(단일 문장·마지막 문장 포함)이 원문 안의 빈 구간이 아닌 범위인지 확인한다
    for start, end in spans:
        if not 0 <= start < end <= len(document_text):
            raise ValueError(f"문장 위치가 원문 범위(0~{len(document_text)})를 벗어납니다: ({start}, {end})")
    if spans and len(probs) != len(spans) - 1:
        raise ValueError(f"경계 확률 수({len(probs)})는 문장 수 - 1({len(spans) - 1})이어야 합니다.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold는 0~1 사이여야 합니다: {threshold}")
    if max_chunk_tokens is not None and max_chunk_tokens <= 0:
        raise ValueError(f"max_chunk_tokens는 양수여야 합니다: {max_chunk_tokens}")
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        if not s1 < e1 <= s2:
            raise ValueError("문장 위치가 겹치거나 순서가 맞지 않습니다.")


def split_by_threshold(n_sentences: int, probs: list[float], threshold: float) -> list[tuple[int, int]]:
    """확률 >= threshold인 틈에서 나눈 문장 그룹 [(첫 문장 번호, 끝 문장 번호+1), ...]."""
    if n_sentences == 0:
        return []
    groups = []
    start = 0
    for gap, p in enumerate(probs):
        if p >= threshold:
            groups.append((start, gap + 1))
            start = gap + 1
    groups.append((start, n_sentences))
    return groups


def enforce_max_tokens(
    group: tuple[int, int],
    probs: list[float],
    too_long: Callable[[int, int], bool],
) -> list[tuple[int, int]]:
    """너무 긴 문장 그룹을 그 안에서 확률이 가장 높은 틈에서 다시 나눈다.

    문장이 하나만 남으면 한도를 넘어도 그대로 둔다. 확률이 같으면 앞쪽 틈을 고른다 (결과 고정).
    재귀 대신 스택으로 처리한다: 확률이 모두 같으면 매번 맨 앞 틈에서 나뉘어 깊이가 문장 수만큼
    깊어지므로, 재귀로는 긴 문서(약 1,000문장 이상)에서 RecursionError가 난다 (#15 리뷰).
    왼쪽 조각을 먼저 처리하므로 결과 순서는 재귀(왼쪽 → 오른쪽)와 같다.
    """
    result: list[tuple[int, int]] = []
    stack = [group]
    while stack:
        first, last = stack.pop()
        if last - first <= 1 or not too_long(first, last):
            result.append((first, last))
            continue
        # 그룹 안의 틈: first ~ last-2 (틈 g = 문장 g와 g+1 사이)
        cut = max(range(first, last - 1), key=lambda g: (probs[g], -g))
        # 스택은 나중에 넣은 것을 먼저 꺼내므로 오른쪽 → 왼쪽 순서로 넣는다
        stack.append((cut + 1, last))
        stack.append((first, cut + 1))
    return result


def chunks_from_probs(
    document_text: str,
    document_id: str,
    patient_id: str,
    chunk_method: str,
    spans: list[Span],
    probs: list[float],
    threshold: float,
    max_chunk_tokens: int | None = None,
    count_tokens: TokenCounter | None = None,
) -> list[dict[str, Any]]:
    """문장 위치와 틈별 경계 확률 → 청크 목록 (docs/schemas.md 3장).

    입력:
        spans: 문장 위치 [(start, end), ...] (원문 오프셋, 문서 순서)
        probs: 틈별 경계 확률 (길이 = 문장 수 - 1)
        threshold: 이 값 이상인 틈에서 나눈다
        max_chunk_tokens: 청크 최대 토큰 수 (None = 제한 없음)
        count_tokens: 텍스트 → 토큰 수 (기본: 공통 KURE-v1 토크나이저, 특수 토큰 제외)
    """
    _validate_inputs(document_text, spans, probs, threshold, max_chunk_tokens)
    if not spans:
        return []

    if count_tokens is None:
        tokenizer = load_tokenizer()

        def count_tokens(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    cache: dict[tuple[int, int], int] = {}

    def group_tokens(first: int, last: int) -> int:
        if (first, last) not in cache:
            cache[(first, last)] = count_tokens(document_text[spans[first][0]: spans[last - 1][1]])
        return cache[(first, last)]

    groups = split_by_threshold(len(spans), probs, threshold)
    if max_chunk_tokens is not None:
        groups = [
            piece for g in groups
            for piece in enforce_max_tokens(g, probs, lambda f, l: group_tokens(f, l) > max_chunk_tokens)
        ]

    chunks = []
    for first, last in groups:
        start, end = spans[first][0], spans[last - 1][1]
        text = document_text[start:end]
        # 청크를 연 틈의 확률 (문서 첫 청크는 None) — 오류 분석용
        open_prob = probs[first - 1] if first > 0 else None
        chunks.append({
            "chunk_id": f"{document_id}-{chunk_method}-{len(chunks) + 1:04d}",
            "patient_id": patient_id,
            "document_id": document_id,
            "chunk_method": chunk_method,
            "text": text,
            "start": start,
            "end": end,
            "token_count": group_tokens(first, last),
            "metadata": {
                "dates": extract_dates(text),
                "drugs": extract_drug_names(text),
                "n_sentences": last - first,
                "boundary_prob": open_prob,
            },
            "source_spans": [{"start": start, "end": end}],
        })
    return chunks


# ===== 문서 → 청크 =====

def chunk_document(
    document_text: str,
    document_id: str,
    patient_id: str,
    method: str,
    scorer: GapScorer,
    config: dict[str, Any] | None = None,
    threshold: float | None = None,
    max_chunk_tokens: int | None = None,
    count_tokens: TokenCounter | None = None,
) -> list[dict[str, Any]]:
    """문서 하나를 학습 기반 청킹으로 나눈다.

    threshold / max_chunk_tokens를 생략하면 방법 이름에 맞는 설정값을 쓴다 (get_inference_settings).
    """
    if not document_text:
        return []
    config = config or load_config()
    default_threshold, default_max = get_inference_settings(method, config)
    spans, probs = predict_gap_probs(scorer, document_text, method, config)
    return chunks_from_probs(
        document_text, document_id, patient_id, method, spans, probs,
        threshold=default_threshold if threshold is None else threshold,
        max_chunk_tokens=default_max if max_chunk_tokens is None else max_chunk_tokens,
        count_tokens=count_tokens,
    )


def chunk_all_documents(
    records: list[dict[str, Any]],
    method: str,
    config: dict[str, Any] | None = None,
    scorer: GapScorer | None = None,
) -> list[dict[str, Any]]:
    """records.jsonl 항목 목록 전체를 학습 기반 청킹으로 나눈다 (모델은 한 번만 불러온다)."""
    config = config or load_config()
    if scorer is None:
        bm = config["boundary_model"]
        scorer = _cached_model(str(checkpoint_dir(method, config)), bm["max_length"], bm["inference_batch_size"])
    chunks: list[dict[str, Any]] = []
    for rec in records:
        chunks.extend(chunk_document(rec["text"], rec["document_id"], rec["patient_id"], method, scorer, config))
    return chunks


@lru_cache(maxsize=2)
def _cached_model(path: str, max_length: int, batch_size: int) -> BoundaryModel:
    # 같은 체크포인트(learned_a3와 그 기반 모델, 현재 learned_a0)는 한 번만 불러온다
    return BoundaryModel(path, max_length=max_length, batch_size=batch_size)


def main() -> None:
    """records.jsonl 전체를 학습 기반 청킹으로 나눠 형식별 청크 수·토큰 수를 출력한다."""
    import statistics

    parser = argparse.ArgumentParser(description="학습 기반 청킹 (A안)")
    parser.add_argument("--method", required=True, help="예: learned_a0, learned_a3")
    args = parser.parse_args()

    config = load_config()
    with (PROJECT_ROOT / config["paths"]["records"]).open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    threshold, max_tokens = get_inference_settings(args.method, config)
    print(f"{args.method}: 체크포인트 {checkpoint_dir(args.method, config)}, "
          f"threshold {threshold}, max_chunk_tokens {max_tokens}")

    chunks = chunk_all_documents(records, args.method, config)
    fmt_of = {r["document_id"]: r["format"] for r in records}
    for fmt in sorted(set(fmt_of.values())):
        tokens = [c["token_count"] for c in chunks if fmt_of[c["document_id"]] == fmt]
        print(f"{fmt}: 청크 {len(tokens)}개, 토큰 평균 {statistics.mean(tokens):.1f} / 최대 {max(tokens)}")


if __name__ == "__main__":
    main()
