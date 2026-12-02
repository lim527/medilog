"""train_boundary.py의 데이터 짝짓기·지표 테스트 (모델 없이 돈다)."""

import pytest

from src.chunking.sentence_splitter import split_sentence_spans
from src.models.boundary_inputs import parse_variant
from src.models.train_boundary import PROJECT_ROOT, boundary_f1, build_parser, train, load_labeled_gaps, output_paths, summarize_f1

TEXT = "진료일: 2024-01-01\n- 암로디핀 5mg, 1회/일\n- 메트포르민 500mg, 2회/일"
RECORDS = [{"document_id": "P001-narrative", "patient_id": "P001", "format": "narrative", "text": TEXT}]
SENTS = [TEXT[s:e] for s, e in split_sentence_spans(TEXT)]


def _row(i, label, patient="P001", rule="disjoint_rx"):
    return {"sample_id": f"P001-narrative-S{i + 1:02d}-S{i + 2:02d}", "patient_id": patient,
            "document_id": "P001-narrative", "sentence_1": SENTS[i], "sentence_2": SENTS[i + 1],
            "label": label, "rule": rule}


def test_gaps_follow_sample_id_and_skip_ambiguous():
    assert len(SENTS) == 3
    rows = [_row(1, "1"), _row(0, "ambiguous")]
    gaps = load_labeled_gaps(RECORDS, rows, {"P001"}, parse_variant("learned_a0").features, 2)
    assert [(g["pair"], g["label"]) for g in gaps] == [((SENTS[1], SENTS[2]), 1)]


def test_other_split_patients_excluded():
    gaps = load_labeled_gaps(RECORDS, [_row(0, "0")], {"P002"}, parse_variant("learned_a0").features, 2)
    assert gaps == []


def test_a2_uses_build_gap_inputs():
    gaps = load_labeled_gaps(RECORDS, [_row(0, "0")], {"P001"}, parse_variant("learned_a2").features, 2)
    assert gaps[0]["pair"][0].startswith("[날짜 2024-01-01]")


def test_sentence_mismatch_raises():
    row = {**_row(0, "0"), "sentence_1": "다른 문장"}
    with pytest.raises(ValueError):
        load_labeled_gaps(RECORDS, [row], {"P001"}, parse_variant("learned_a0").features, 2)


def test_f1_and_non_rx_exclusion():
    assert boundary_f1([1, 1, 0, 0], [1, 0, 0, 1])["f1"] == 0.5
    gaps = [{"label": 1, "format": "narrative", "rule": "visit_change"},
            {"label": 0, "format": "narrative", "rule": "non_rx_sentence"}]
    out = summarize_f1(gaps, [0.9, 0.8], threshold=0.5)
    assert out["narrative"]["all"]["f1"] == pytest.approx(0.6667)
    assert out["narrative"]["excluding_non_rx"]["f1"] == 1.0
    assert out["table"]["all"]["n"] == 0


def test_limit_saves_to_trial_paths():
    paths = {"boundary_models_dir": "results/boundary_models", "results_dir": "results"}
    model_dir, metrics_path = output_paths(paths, "a0", None)
    assert model_dir == PROJECT_ROOT / "results/boundary_models/learned_a0"
    assert metrics_path == PROJECT_ROOT / "results/boundary/a0_metrics.json"
    trial_model, trial_metrics = output_paths(paths, "a0", 200)
    assert trial_model == PROJECT_ROOT / "results/boundary_models/trial/learned_a0"
    assert trial_metrics == PROJECT_ROOT / "results/boundary/trial/a0_metrics.json"
    assert parse_variant("learned_a0").model_name == model_dir.name  # 정식 경로 = learned_chunker가 읽는 이름


@pytest.mark.parametrize("argv", [["--limit", "0"], ["--limit", "-1"], ["--epochs", "0"], ["--batch-size", "0"]])
def test_non_positive_args_rejected(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_positive_and_missing_args():
    args = build_parser().parse_args(["--limit", "5", "--epochs", "1", "--batch-size", "2"])
    assert (args.limit, args.epochs, args.batch_size) == (5, 1, 2)
    args = build_parser().parse_args([])
    assert (args.limit, args.epochs, args.batch_size) == (None, None, None)  # 없으면 config 기본값


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"epochs": 0}, {"batch_size": -1}])
def test_train_rejects_non_positive(kwargs):
    with pytest.raises(ValueError):
        train("a0", **kwargs)  # 데이터·모델 로드 전에 거부 → 정식 산출물 안 건드림


def test_limit_path_by_none_not_truthiness():
    paths = {"boundary_models_dir": "results/boundary_models", "results_dir": "results"}
    assert "trial" in output_paths(paths, "a0", 1)[0].parts
    assert "trial" not in output_paths(paths, "a0", None)[0].parts
