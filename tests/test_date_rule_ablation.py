"""
R1 보수적 규칙 제거 비교 테스트 (src/evaluation/date_rule_ablation.py).

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_date_rule_ablation.py -q
"""

from __future__ import annotations

import pytest

from src.chunking import date_rule_chunker
from src.evaluation import date_rule_ablation as ab

# 방문 2개. 두 번째 방문은 날짜가 문장 중간에 있어 R0 규칙이 방문 시작으로 못 알아본다 (규칙 4 대상)
DOC = ("2026-01-10 내과 진료.\n로사르탄 50mg을 하루 1번 복용한다.\n"
       "진료일은 2026-03-05이며 내과 진료.\n암로디핀 5mg을 하루 1번 복용한다.")


def _date_spans(rules_off):
    chunks = ab.chunk_with_rules_off([{"document_id": "D", "patient_id": "P", "text": DOC}], rules_off, "rule")
    rx = [c for c in chunks if c["metadata"]["chunk_kind"] == "prescription"]
    return [c["metadata"]["date_span"] for c in rx]


def test_rule4_off_attaches_previous_visit_date():
    # "진료일은 …" 문장은 약 이름이 없어 R0가 앞 처방 묶음에 이어 붙인다 → 규칙 4는 그 묶음부터 날짜를 붙이지 않는다
    # 규칙 4를 끄면 두 번째 방문 처방(암로디핀)에 첫 방문 날짜가 잘못 붙는다 (오연결)
    first_date = [0, len("2026-01-10 내과 진료.")]
    assert _date_spans(()) == [None, None]
    assert _date_spans(("rule4",)) == [first_date, first_date]


def test_patch_is_restored_after_run():
    _date_spans(("rule4", "rule5"))
    assert date_rule_chunker.has_unrecognized_date.__name__ == "has_unrecognized_date"
    assert date_rule_chunker.is_past_reference.__name__ == "is_past_reference"


def test_variants_cover_each_rule():
    assert ab.VARIANTS["current"] == ()
    assert set(ab.VARIANTS["no_rule4_rule5"]) == set(ab.RULE_FUNCTIONS)


@pytest.fixture(scope="module")
def results():
    return ab.run(ab.learned_chunker.load_config())


def test_real_data_counts_sum_and_current_matches_metrics(results):
    import json
    metrics = json.loads((ab.PROJECT_ROOT / "results/generalization/metrics.json").read_text(encoding="utf-8"))
    for key, r in results.items():
        for d in r["date_link"].values():
            assert d["rx_total"] > 0
            assert d["correct"] + d["wrong"] + d["missing"] == d["rx_total"]
    # current 조건은 evaluate_generalization의 R1 결과와 같아야 한다
    for set_name in ("original", "generalization"):
        saved = metrics[f"{set_name}/simple_rule_date"]["date_link"]
        for fmt, d in results[f"{set_name}/current"]["date_link"].items():
            assert (d["correct"], d["wrong"], d["missing"]) == (saved[fmt]["correct"], saved[fmt]["wrong"], saved[fmt]["missing"])


def test_real_data_rule4_prevents_mislinks(results):
    # 일반화 서술형: 현재 규칙은 틀림 0, 규칙 4를 끄면 틀림이 생긴다
    assert results["generalization/current"]["date_link"]["narrative"]["wrong"] == 0
    assert results["generalization/no_rule4"]["date_link"]["narrative"]["wrong"] > 0
