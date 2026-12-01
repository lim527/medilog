"""
학습 기반 청킹(A안) 테스트: 입력 만들기(src/models/boundary_inputs.py)와
경계 확률 → 청크 변환(src/chunking/learned_chunker.py).

실제 체크포인트 없이 도는 테스트다. 경계 확률은 가짜 scorer로 넣고,
체크포인트 로딩은 작게 무작위로 초기화한 모델을 임시 폴더에 저장해서 확인한다
(klue/roberta-base 토크나이저가 로컬 캐시에 없으면 그 테스트만 건너뜀).

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_learned_chunker.py -q
"""

from __future__ import annotations

import pytest

from src.chunking import learned_chunker as lc
from src.chunking.sentence_splitter import split_sentence_spans
from src.models.boundary_inputs import InputFeatures, build_gap_inputs, parse_variant

CONFIG = lc.load_config()

NARRATIVE = (
    "2026년 5월 15일 내과 진료. 진단은 고혈압이다. "
    "암로디핀 5mg을 1일 1회 복용한다. 30일분을 처방하였다.\n"
    "2026년 8월 8일 내과 진료. 로사르탄 50mg을 1일 1회 복용한다."
)
# 문장: 0 날짜 / 1 진단 / 2 암로디핀 / 3 30일분 / 4 날짜 / 5 로사르탄  → 틈 5개


def char_count(text: str) -> int:
    """테스트용 토큰 수: 글자 수 (토크나이저 없이 결과를 손으로 계산할 수 있게)."""
    return len(text)


class FakeScorer:
    """정해 둔 확률을 돌려주고, 받은 입력을 기록한다."""

    def __init__(self, probs):
        self.probs = probs
        self.pairs = None

    def predict_proba(self, pairs):
        self.pairs = list(pairs)
        return list(self.probs)


def spans_of(text):
    return split_sentence_spans(text)


# ===== 방법 이름 해석 =====

def test_parse_variant_versions():
    a0 = parse_variant("learned_a0")
    assert (a0.model_name, a0.features, a0.tuned_inference) == ("learned_a0", InputFeatures(), False)

    a1 = parse_variant("learned_a1")
    assert a1.features == InputFeatures(use_context=True)

    a2 = parse_variant("learned_a2")
    assert a2.features == InputFeatures(True, True, True) and not a2.tuned_inference

    # A3는 새 모델이 아니라 A2 모델 + 튜닝된 추론 설정
    a3 = parse_variant("learned_a3")
    assert (a3.model_name, a3.features, a3.tuned_inference) == ("learned_a2", a2.features, True)


def test_parse_variant_ablation():
    v = parse_variant("learned_a2_no_date")
    assert v.model_name == "learned_a2_no_date"
    assert v.features == InputFeatures(use_context=True, use_date=False, use_drug=True)

    v = parse_variant("learned_a3_no_context")
    assert v.model_name == "learned_a2_no_context" and v.tuned_inference
    assert v.features == InputFeatures(use_context=False, use_date=True, use_drug=True)


@pytest.mark.parametrize("bad", ["learned", "learned_a9", "learned_a2_no_xyz", "fixed_256"])
def test_parse_variant_rejects_unknown(bad):
    with pytest.raises(ValueError):
        parse_variant(bad)


# ===== 입력 만들기 =====

SENTS = ["2026년 5월 15일 내과 진료.", "암로디핀 5mg을 1일 1회 복용한다.",
         "2026년 8월 8일 내과 진료.", "로사르탄 50mg을 1일 1회 복용한다."]


def test_a0_inputs_are_sentence_pairs():
    pairs = build_gap_inputs(SENTS, InputFeatures())
    assert pairs == list(zip(SENTS, SENTS[1:]))


def test_a1_inputs_add_context_on_correct_side():
    pairs = build_gap_inputs(SENTS, InputFeatures(use_context=True), context_sentences=1)
    # 틈 1 (문장 1|2): 앞쪽 = 문장 0 1, 뒤쪽 = 문장 2 3 → 틈은 text_a 끝과 text_b 시작 사이
    assert pairs[1] == (f"{SENTS[0]} {SENTS[1]}", f"{SENTS[2]} {SENTS[3]}")
    # 문서 끝에서는 있는 문장까지만
    assert pairs[2] == (f"{SENTS[1]} {SENTS[2]}", SENTS[3])


def test_a2_inputs_add_date_and_drug_from_raw_text():
    pairs = build_gap_inputs(SENTS, InputFeatures(use_date=True, use_drug=True))
    # 틈 0: 같은 방문 → 앞·뒤 날짜 같음, 뒤 문장의 약물
    assert pairs[0] == (f"[날짜 2026-05-15] [약물 없음] {SENTS[0]}",
                        f"[날짜 2026-05-15] [약물 암로디핀] {SENTS[1]}")
    # 틈 1: 뒤 문장이 새 날짜 문장 → 뒤 날짜가 바뀜
    assert pairs[1] == (f"[날짜 2026-05-15] [약물 암로디핀] {SENTS[1]}",
                        f"[날짜 2026-08-08] [약물 없음] {SENTS[2]}")


def test_inputs_short_documents():
    assert build_gap_inputs([], InputFeatures()) == []
    assert build_gap_inputs(["한 문장."], InputFeatures(True, True, True)) == []


# ===== 확률 → 청크 =====

def test_split_by_threshold():
    probs = [0.1, 0.9, 0.5, 0.49]
    assert lc.split_by_threshold(5, probs, 0.5) == [(0, 2), (2, 3), (3, 5)]
    assert lc.split_by_threshold(5, probs, 1.0) == [(0, 5)]
    assert lc.split_by_threshold(5, probs, 0.0) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert lc.split_by_threshold(1, [], 0.5) == [(0, 1)]
    assert lc.split_by_threshold(0, [], 0.5) == []


def test_chunks_cover_document_and_keep_raw_text():
    spans = spans_of(NARRATIVE)
    probs = [0.1, 0.2, 0.3, 0.95, 0.4]   # 틈 3(문장 3|4, 방문 변경)에서만 나눔
    chunks = lc.chunks_from_probs(NARRATIVE, "P001-narrative", "P001", "learned_a0",
                                  spans, probs, threshold=0.5, count_tokens=char_count)
    assert len(chunks) == 2
    for c in chunks:
        # 원문 연속 구간 그대로 (span 보존)
        assert c["text"] == NARRATIVE[c["start"]:c["end"]]
        assert c["source_spans"] == [{"start": c["start"], "end": c["end"]}]
        assert c["chunk_method"] == "learned_a0"
        assert c["document_id"] == "P001-narrative" and c["patient_id"] == "P001"
        assert c["token_count"] == len(c["text"])
    assert chunks[0]["start"] == spans[0][0] and chunks[-1]["end"] == spans[-1][1]
    assert chunks[0]["text"].endswith("30일분을 처방하였다.")
    assert chunks[1]["text"].startswith("2026년 8월 8일")
    assert [c["chunk_id"] for c in chunks] == ["P001-narrative-learned_a0-0001", "P001-narrative-learned_a0-0002"]
    assert chunks[0]["metadata"]["boundary_prob"] is None
    assert chunks[1]["metadata"]["boundary_prob"] == 0.95
    assert chunks[0]["metadata"]["dates"] == ["2026-05-15"]
    assert chunks[0]["metadata"]["drugs"] == ["암로디핀"]


def test_max_tokens_splits_at_highest_prob_gap_inside():
    spans = spans_of(NARRATIVE)
    probs = [0.1, 0.3, 0.2, 0.4, 0.05]   # 임계값 0.9 → 처음엔 문서 전체가 한 청크
    whole = lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a3", spans, probs, 0.9,
                                 max_chunk_tokens=None, count_tokens=char_count)
    assert len(whole) == 1

    # 문서 전체보다 작은 한도 → 가장 확률 높은 틈 3(0.4)에서 먼저 나눔
    first_two = len(NARRATIVE[spans[0][0]:spans[3][1]])
    chunks = lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a3", spans, probs, 0.9,
                                  max_chunk_tokens=first_two, count_tokens=char_count)
    assert [c["metadata"]["n_sentences"] for c in chunks] == [4, 2]
    assert all(c["token_count"] <= first_two for c in chunks)


def test_max_tokens_never_cuts_inside_sentence():
    spans = spans_of(NARRATIVE)
    probs = [0.0] * 5
    chunks = lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a3", spans, probs, 0.5,
                                  max_chunk_tokens=1, count_tokens=char_count)
    # 한도가 문장보다 작으면 문장 하나씩까지만 나누고 문장 안은 자르지 않는다
    assert [(c["start"], c["end"]) for c in chunks] == spans


def test_max_tokens_ties_pick_earlier_gap():
    assert lc.enforce_max_tokens((0, 3), [0.5, 0.5], lambda f, l: l - f > 2) == [(0, 1), (1, 3)]


def _recursive_reference(group, probs, too_long):
    """#15 이전의 재귀 구현 (분할 우선순위·동률 처리 비교 기준)."""
    first, last = group
    if last - first <= 1 or not too_long(first, last):
        return [group]
    cut = max(range(first, last - 1), key=lambda g: (probs[g], -g))
    return (_recursive_reference((first, cut + 1), probs, too_long)
            + _recursive_reference((cut + 1, last), probs, too_long))


def test_max_tokens_same_result_as_recursive_version():
    import random

    rng = random.Random(CONFIG["seed"])
    for _ in range(300):
        n = rng.randint(1, 40)
        # 동률이 자주 나오도록 확률을 몇 개 값으로만 뽑는다
        probs = [rng.choice([0.1, 0.3, 0.3, 0.7]) for _ in range(n - 1)]
        sizes = [rng.randint(1, 10) for _ in range(n)]
        limit = rng.randint(1, 30)

        def too_long(f, l):
            return sum(sizes[f:l]) > limit

        assert lc.enforce_max_tokens((0, n), probs, too_long) == _recursive_reference((0, n), probs, too_long)


def test_max_tokens_long_document_without_recursion_error():
    # 확률이 모두 같고 한 문장씩 나눠야 하는 1,100문장 → 재귀 구현은 RecursionError (#15 리뷰)
    n = 1100
    groups = lc.enforce_max_tokens((0, n), [0.5] * (n - 1), lambda f, l: l - f > 1)
    assert groups == [(i, i + 1) for i in range(n)]


def test_chunks_from_probs_long_document_one_sentence_each():
    n = 1100
    text = " ".join(f"문장{i}." for i in range(n))
    spans = spans_of(text)
    assert len(spans) == n
    chunks = lc.chunks_from_probs(text, "D", "P", "learned_a3", spans, [0.5] * (n - 1), 0.9,
                                  max_chunk_tokens=1, count_tokens=char_count)
    assert [(c["start"], c["end"]) for c in chunks] == spans


@pytest.mark.parametrize("spans", [
    [(-1, 5)],                                   # 단일 문장, 음수 시작
    [(0, len(NARRATIVE) + 1)],                   # 단일 문장, 원문 길이 초과
    [(3, 3)],                                    # 단일 문장, 빈 구간
    [(0, 5), (6, len(NARRATIVE) + 10)],          # 마지막 문장이 원문 길이 초과
    [(-2, 5), (6, 10)],                          # 첫 문장 음수 시작
])
def test_chunks_from_probs_rejects_spans_outside_document(spans):
    with pytest.raises(ValueError, match="원문 범위"):
        lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a0", spans, [0.5] * (len(spans) - 1), 0.5,
                             count_tokens=char_count)


def test_chunks_from_probs_accepts_single_sentence_at_document_edges():
    text = "암로디핀 5mg을 1일 1회 복용한다."
    chunks = lc.chunks_from_probs(text, "D", "P", "learned_a0", [(0, len(text))], [], 0.5,
                                  count_tokens=char_count)
    assert [(c["start"], c["end"]) for c in chunks] == [(0, len(text))]
    assert chunks[0]["source_spans"] == [{"start": 0, "end": len(text)}]


def test_chunks_from_probs_validates_inputs():
    spans = spans_of(NARRATIVE)
    with pytest.raises(ValueError):
        lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a0", spans, [0.1], 0.5, count_tokens=char_count)
    with pytest.raises(ValueError):
        lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a0", spans, [0.1] * 5, 1.5, count_tokens=char_count)
    with pytest.raises(ValueError):
        lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a0", spans, [0.1] * 5, 0.5,
                             max_chunk_tokens=0, count_tokens=char_count)
    assert lc.chunks_from_probs("", "D", "P", "learned_a0", [], [], 0.5, count_tokens=char_count) == []


def test_default_token_count_uses_common_kure_tokenizer():
    spans = spans_of(NARRATIVE)
    chunks = lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a0", spans, [0.0] * 5, 0.5)
    tok = lc.load_tokenizer()
    assert chunks[0]["token_count"] == len(tok(NARRATIVE, add_special_tokens=False)["input_ids"])


# ===== 문서 → 청크 (가짜 scorer) =====

def test_inference_settings_per_version():
    bm = CONFIG["boundary_model"]
    assert lc.get_inference_settings("learned_a0", CONFIG) == (bm["default_threshold"], None)
    assert lc.get_inference_settings("learned_a2_no_date", CONFIG) == (bm["default_threshold"], None)
    assert lc.get_inference_settings("learned_a3", CONFIG) == (bm["threshold"], bm["max_chunk_tokens"])


def test_checkpoint_dir_a3_uses_a2_model():
    assert lc.checkpoint_dir("learned_a3", CONFIG) == lc.checkpoint_dir("learned_a2", CONFIG)
    assert lc.checkpoint_dir("learned_a3", CONFIG).name == "learned_a2"


def test_chunk_document_with_fake_scorer_uses_variant_inputs():
    scorer = FakeScorer([0.1, 0.2, 0.3, 0.95, 0.4])
    chunks = lc.chunk_document(NARRATIVE, "P001-narrative", "P001", "learned_a2", scorer, CONFIG,
                               count_tokens=char_count)
    assert len(chunks) == 2
    assert len(scorer.pairs) == 5
    # A2 입력이 들어갔는지 (날짜·약물 정보 머리말)
    assert scorer.pairs[0][0].startswith("[날짜 2026-05-15] [약물 없음]")


def test_chunk_document_rejects_wrong_prob_count():
    with pytest.raises(ValueError):
        lc.chunk_document(NARRATIVE, "D", "P", "learned_a0", FakeScorer([0.5]), CONFIG, count_tokens=char_count)


def test_chunk_all_documents_with_fake_scorer():
    records = [
        {"document_id": "P001-narrative", "patient_id": "P001", "text": NARRATIVE},
        {"document_id": "P002-narrative", "patient_id": "P002", "text": "2026년 1월 2일 내과 진료."},
    ]

    class AlwaysSplit:
        def predict_proba(self, pairs):
            return [1.0] * len(pairs)

    chunks = lc.chunk_all_documents(records, "learned_a0", CONFIG, scorer=AlwaysSplit())
    assert len(chunks) == 6 + 1
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


# ===== 실제 체크포인트 형식 로딩 (작은 무작위 모델) =====

def _local_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(CONFIG["boundary_model"]["backbone"], local_files_only=True)
    except OSError:
        pytest.skip("klue/roberta-base 토크나이저가 로컬 캐시에 없음")


def test_boundary_model_loads_saved_checkpoint(tmp_path):
    import torch
    from transformers import AutoModelForSequenceClassification, RobertaConfig

    tokenizer = _local_tokenizer()
    torch.manual_seed(CONFIG["seed"])
    tiny = RobertaConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=64, max_position_embeddings=300,
                         num_labels=2, pad_token_id=tokenizer.pad_token_id)
    ckpt = tmp_path / "learned_a2"
    AutoModelForSequenceClassification.from_config(tiny).save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)

    config = {**CONFIG, "paths": {**CONFIG["paths"], "boundary_models_dir": str(tmp_path)}}
    # A3 → learned_a2 폴더. CPU 고정 (macOS에서는 스레드 1개로 제한되어 faiss와 같이 돌아도 안전)
    model = lc.load_boundary_model("learned_a3", config, device="cpu")

    spans, probs = lc.predict_gap_probs(model, NARRATIVE, "learned_a3", config)
    assert len(probs) == len(spans) - 1 == 5
    assert all(0.0 <= p <= 1.0 for p in probs)

    chunks = lc.chunks_from_probs(NARRATIVE, "D", "P", "learned_a3", spans, probs, 0.5, 64)
    assert "".join(c["text"] for c in chunks).replace(" ", "").replace("\n", "") == \
        NARRATIVE.replace(" ", "").replace("\n", "")


def test_missing_checkpoint_message(tmp_path):
    config = {**CONFIG, "paths": {**CONFIG["paths"], "boundary_models_dir": str(tmp_path)}}
    with pytest.raises(FileNotFoundError, match="train_boundary"):
        lc.load_boundary_model("learned_a0", config)
