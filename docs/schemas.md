# 데이터 스키마 정의

MediLog 프로젝트에서 공통으로 쓰는 JSON 스키마 3종을 정리한 문서.
모든 전처리/청킹/검색/평가 코드는 여기 정의된 필드명을 그대로 따른다.

## 1. 가상 환자 정답 JSON (`data/gold/`)

실제 환자 정보가 아닌, Python으로 생성한 가상 환자의 진료 기록 정답 데이터.
청킹·임베딩·검색 코드는 이 파일을 절대 읽지 않는다 (평가 코드만 사용).

```json
{
  "patient_id": "P001",
  "visits": [
    {
      "visit_id": "P001-V1",
      "date": "2026-09-03",
      "department": "내과",
      "diagnoses": ["고혈압"],
      "prescriptions": [
        {
          "rx_id": "P001-V1-R1",
          "drug": "암로디핀",
          "dose": "5mg",
          "freq": "1일 1회",
          "timing": "아침 식후",
          "days": 30,
          "status": "신규",
          "previous_rx_id": null
        }
      ],
      "note": "혈압 152/94."
    }
  ]
}
```

필드 설명:
- `status`: `신규` / `유지` / `용량변경` / `중단` 중 하나.
- `previous_rx_id`: 이전 방문의 같은 약 처방 id (R3 규칙 - 과거/현재 청크 연결에서 참고하는 정답 필드. 청킹 코드가 직접 읽으면 안 됨).

## 2. 평가 질문 (`data/evaluation/`)

```json
{
  "qid": "P001-Q3",
  "patient_id": "P001",
  "question": "혈압약 지금 몇 mg 먹어야 해요?",
  "question_type": "current_dose",
  "answer": "10mg",
  "gold_rx_ids": ["P001-V2-R1"],
  "gold_evidence_spans": [{"start": 120, "end": 145}],
  "distractor_rx_ids": ["P001-V1-R1"]
}
```

필드 설명:
- `gold_rx_ids`: 정답을 뒷받침하는 처방 id 목록.
- `distractor_rx_ids`: 정답처럼 보이지만 아닌 처방 id (오답 유도용). 평가 코드만 사용.

## 3. 청크 (모든 청킹 방법 공통 출력 형식)

Fixed-size, Structure-aware, Simple Rule(R0), 규칙 기반(B안), 학습 기반(A안) 모두
동일한 출력 스키마를 사용해야 비교/평가가 가능하다.

```json
{
  "chunk_id": "C001",
  "patient_id": "P001",
  "document_id": "DOC001",
  "chunk_method": "fixed_256",
  "text": "...",
  "start": 120,
  "end": 145,
  "token_count": 20,
  "metadata": {
    "dates": ["2026-10-01"],
    "drugs": ["암로디핀"]
  },
  "source_spans": [{"start": 120, "end": 145}]
}
```

필드 설명:
- `chunk_method`: 어떤 청킹 방법으로 만들어졌는지 (예: `fixed_256`, `structure_aware`, `simple_rule`, `rule_based`, `learned`).
- `start`/`end`: 원본 문서 기준 문자 오프셋.
- `source_spans`: 이 청크가 원본 문서의 어느 구간(들)을 모아 만들어졌는지 (R2/R3처럼 여러 구간을 연결하는 경우 2개 이상이 될 수 있음).
- `metadata.dates`, `metadata.drugs`: 청크 안에 등장하는 날짜/약물명 (검색 필터링, 오류 분석용).

## 4. 평가 결과 CSV (`results/`)

청킹 방법(`chunk_method`)별 검색/답변 평가 결과를 질문(`qid`) 단위로 한 줄씩 기록하는 CSV.
`src/evaluation/evaluate_retrieval.py`, `evaluate_answers.py`의 출력을 모아서 만든다.

| 필드 | 설명 |
| --- | --- |
| `qid` | 평가 질문 id (평가 질문 스키마의 `qid`) |
| `patient_id` | 환자 id |
| `chunk_method` | 이 행이 어떤 청킹 방법의 결과인지 (`fixed_256`, `structure_aware`, `simple_rule`, `rule_based`, `learned` 등) |
| `retrieved_chunk_ids` | 검색된 Top-K 청크 id 목록 (예: `"C001;C004;C010"`, `;`로 구분) |
| `retrieved_token_count` | 검색된 Top-K 청크 전체의 토큰 수 합 (`compute_retrieved_context_token_count` 결과) |
| `evidence_recall` | 정답 근거가 검색 결과에 하나라도 포함되면 1, 아니면 0 (`compute_recall_at_k`의 질문 단위 값) |
| `relation_complete` | 관계 완전성: 정답 근거(`gold_evidence_spans`)가 전부 포함되면 1, 아니면 0 (`compute_relation_completeness`) |
| `distractor_contamination` | 혼입: 검색 결과에 `distractor_rx_ids` 근거가 포함되면 1, 아니면 0 (`compute_distractor_contamination`) |
| `generated_answer` | 생성된 답변 문자열 |
| `answer_correct` | 생성된 답변이 정답과 일치하면 1, 아니면 0 (`is_answer_correct`) |
| `mislink_error` | 처방 오연결 오류(다른 약/다른 날짜 값을 답함)면 1, 아니면 0 (`is_mislink_error`) |

## 5. 경계 학습 샘플 (`data/interim/boundary_labels.json`, A안)

`src/preprocess/make_boundary_labels.py`가 생성하는, 경계 분류 모델(`src/models/train_boundary.py`)
학습용 인접 문장 쌍 샘플. `label`이 `ambiguous`인 샘플은 학습에 쓰지 않고
`data/interim/boundary_labels_ambiguous.json`에 따로 저장한다.

```json
{
  "sample_id": "P001-DOC001-S03-S04",
  "patient_id": "P001",
  "sentence_1": "암로디핀 5mg을 1일 1회 아침 식후로 복용한다.",
  "sentence_2": "30일분을 처방하였다.",
  "label": "0"
}
```

필드 설명:
- `sentence_1`, `sentence_2`: 문서에서 인접한 두 문장. 라벨 판단에는 정답 JSON(`data/gold/`)의
  `rx_id`/`status`/`date` 등을 참고하지만, 그 값 자체는 문장 텍스트에 포함하지 않는다
  (정답 누출 방지).
- `label`: `"0"`(경계 아님, 같은 처방 설명 연속), `"1"`(경계, 다른 날짜 처방 또는 같은 날짜
  다른 처방), `"ambiguous"`(공통 속성 설명 문장·이전 처방 참조·한 문장 다중 처방 - 학습 제외,
  비율만 집계).
