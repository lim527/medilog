# 데이터 스키마 정의

MediLog 프로젝트에서 공통으로 쓰는 JSON 스키마 3종을 정리한 문서.
모든 전처리/청킹/검색/평가 코드는 여기 정의된 필드명을 그대로 따른다.

## 1. 가상 환자 정답 JSON (`data/gold/`)

실제 환자 정보가 아닌, Python으로 생성한 가상 환자의 진료 기록 정답 데이터.
청킹·임베딩·검색 코드는 이 파일을 절대 읽지 않는다 (평가 코드만 사용).

`src/preprocess/generate_patients.py`가 만들며, `data/gold/patients.jsonl`에 한 줄에 환자 한 명씩 저장한다.

```json
{
  "patient_id": "P001",
  "visits": [
    {
      "visit_id": "P001-V1",
      "date": "2026-09-03",
      "department": "내과",
      "diagnoses": ["고혈압", "당뇨"],
      "prescriptions": [
        {
          "rx_id": "P001-V1-R1",
          "drug_id": "D01",
          "drug": "암로디핀",
          "dose": "5mg",
          "freq": "1일 1회",
          "timing": "아침",
          "days": 30,
          "status": "new",
          "previous_rx_id": null
        }
      ]
    }
  ]
}
```

필드 설명:
- `drug_id`, `drug`: `configs/drug_list.csv`의 `drug_id`, `name`.
- `freq`: `1일 1회` / `1일 2회` / `1일 3회` / `필요시` 중 하나.
- `timing`: 약물 목록의 `timing` 값 (비어 있으면 `null`).
- `days`: 처방 일수 (필요시 복용 약은 `null`).
- `status`: 아래 영어 코드 5개 중 하나. 한글 이름은 나중에 문장으로 바꿀 때만 사용한다.

  | 코드 | 한글 | 의미 | `previous_rx_id` |
  | --- | --- | --- | --- |
  | `new` | 신규 | 새로 처방한 약 | `null` |
  | `maintain` | 유지 | 이전과 같은 약·용량·횟수 | 직전 방문의 같은 약 rx_id |
  | `dose_change` | 용량변경 | 용량 또는 횟수 중 하나 이상 변경 | 직전 방문의 같은 약 rx_id |
  | `drug_switch` | 약변경 | 같은 계열(`exclusive_group`)의 다른 약으로 교체 | 직전 방문의 이전 약 rx_id |
  | `stop` | 중단 | 복용 중단 | 직전 방문의 같은 약 rx_id |

- `drug_switch`는 새 약의 처방에서 `previous_rx_id`로 이전 약을 가리킨다. 이전 약에는 `stop`을 따로 만들지 않는다.
- `stop` 처방은 `dose`, `freq`, `timing`, `days`가 모두 `null`이다. 중단한 약은 이후 방문에 다시 나오지 않는다.
- `diagnoses`는 그 방문에 처방된 약(중단 제외)의 `disease`에서 자동으로 만든다 (`고혈압·심부전`은 `고혈압`, `심부전`으로 나눔).
- `previous_rx_id`는 R3 규칙(과거/현재 청크 연결)의 정답 필드이므로 청킹 코드가 직접 읽으면 안 된다.
- `note` 필드는 현재 단계에서는 쓰지 않는다.

### 정답 위치 flags (`data/gold/record_spans.jsonl`)

`render_records.py`가 서술형 문서의 `spans`와 `sentences` 항목마다 `flags`(문자열 리스트)를 붙인다. 표형 문서와 날짜·진단 문장은 빈 리스트다.

| flag | 의미 |
| --- | --- |
| `shared_attribute` | 두 처방을 묶고 횟수·복용 시점을 "두 약 모두 …"처럼 한 번만 말하는 템플릿의 문장 |
| `multi_rx_sentence` | 한 문장에 두 처방이 함께 들어간 템플릿의 문장 |
| `prior_reference` | 이전 처방만 따로 말하는 문장 (예: "이전에는 하루 세 번 복용하였다."). 템플릿 이름이 아니라 문장에 이전 처방 값만 있고 현재 처방 값이 없는지로 판별하므로 held_out 템플릿에도 똑같이 붙는다. 이전 값과 현재 값을 한 문장에 함께 쓴 문장(예: "20mg에서 40mg으로 증량하였다")은 일반 처방 문장으로 보고 붙이지 않는다 |

flags는 A안 경계 라벨을 직접 정하지 않는다. 라벨은 `rx_ids` 집합 비교로 정하고, `prior_reference`만 앞 문장과 처방이 다를 때 `ambiguous`로 만든다 (판단 순서는 5장). flags는 질문 hard 표시·오류 분석에 쓴다.

flags는 문장 단위로 붙는다. 같은 처방이라도 문장마다 flags가 다를 수 있으므로 (예: `dose_change_3`은 첫 문장 `[]`, 둘째 문장 `["prior_reference"]`) 처방 단위로 볼 때는 그 처방의 모든 span flags를 합친다.

## 1-1. 약물 목록 (`configs/drug_list.csv`)

가상 환자 처방을 만들 때 쓰는 약 30종의 목록. 경로는 `configs/default.yaml`의 `paths.drug_list`.
용량은 연구용 가상 데이터를 위한 흔한 범위이며, 실제 처방 근거로 쓰지 않는다.

| 컬럼 | 설명 |
| --- | --- |
| `drug_id` | 약 id (`D01`~`D30`) |
| `name` | 약 이름 (정답 JSON의 `drug`) |
| `disease` | 대상 질환. 여러 개면 `·`로 구분 (예: `고혈압·심부전`) |
| `drug_class` | 약 계열 (예: `CCB`, `ARB`, `스타틴`) |
| `exclusive_group` | 동시 처방 금지 그룹. 비어 있으면 제약 없음 |
| `doses` | 가능한 용량 선택지, `\|`로 구분 (예: `5mg\|10mg`) |
| `freq_options` | 가능한 하루 복용 횟수 선택지, `\|`로 구분 (`1`, `2`, `3`, `PRN` = 필요시 복용) |
| `timing` | 복용 시점 (예: `아침`, `식후`). 비어 있으면 지정 없음 |
| `confusable_with` | 이름이 헷갈리기 쉬운 약 이름 (어려운 사례 생성용) |
| `notes` | 참고 메모 (생성에는 쓰지 않음) |

처방 제약:
- `exclusive_group`이 같은 약은 한 환자에게 동시에(같은 방문에) 처방하지 않는다.
- `thyroid_hypo`(갑상선기능저하증)와 `thyroid_hyper`(갑상선기능항진증) 약은 한 환자에게 같이 처방하지 않는다.
- 같은 `exclusive_group` 안에서 방문 사이에 약을 바꾸는 것은 허용한다 (`drug_switch`).

## 2. 평가 질문 (`data/evaluation/questions.jsonl`)

`src/preprocess/generate_questions.py`가 만든다. 경로는 `configs/default.yaml`의 `paths.questions`.

```json
{
  "qid": "P004-Q1",
  "patient_id": "P004",
  "question": "푸로세미드 바꾸기 전 용량이 얼마였죠?",
  "question_type": "dose_history",
  "answer": "20mg",
  "gold_rx_ids": ["P004-V3-R2"],
  "gold_evidence_spans": [
    {"document_id": "P004-narrative", "start": 554, "end": 574, "hard": false},
    {"document_id": "P004-narrative", "start": 575, "end": 591, "hard": true},
    {"document_id": "P004-narrative", "start": 592, "end": 612, "hard": false},
    {"document_id": "P004-table", "start": 475, "end": 511, "hard": false}
  ],
  "distractor_rx_ids": []
}
```
(서술형 근거 3문장: "푸로세미드는 40mg으로 증량하였다." / "이전에는 20mg 복용하였다."(prior_reference → hard) / "하루 한 번 복용은 그대로 유지한다.")

필드 설명:
- `question`: 환자 말투 질문. 청킹·검색 쪽으로는 이 문장만 넘긴다. 정답 값(용량 숫자, 바꾼 약 이름 등)은 넣지 않는다.
- `question_type`: 아래 5종 중 하나. "지금"은 환자의 마지막 방문 기준이다.

  | 코드 | 묻는 것 | `answer` 예 |
  | --- | --- | --- |
  | `current_dose` | 현재 용량 | `10mg` |
  | `dose_history` | 용량이 바뀌기 전 용량 (용량이 한 번만 바뀐 약) | `20mg` |
  | `frequency` | 현재 하루 복용 횟수 | `2회/일`, `필요시` |
  | `stop` | 중단한 약을 지금도 먹는지 | `중단` |
  | `drug_switch` | 같은 계열로 바꾼 뒤 지금 먹는 약 | `로사르탄` |

- `answer`: `normalize.py`로 정규화한 값 (용량 `normalize_dose_unit`, 횟수 `normalize_frequency`). 채점도 생성 답변을 같은 함수로 정규화한 뒤 비교한다. 교체 전 약을 "지금" 기준으로 물으면 정답은 `중단`이다.
- `gold_rx_ids`: 정답을 뒷받침하는 처방 id 목록.
- `gold_evidence_spans`: 정답 근거 위치 목록. **서술형·표형 문서의 근거를 모두** 넣는다. 각 항목은 `document_id`, 원문 기준 `start`/`end`, `hard`.
  - 한 처방이 여러 문장에 걸치면 문장마다 항목을 하나씩 둔다 (관계 완전성은 해당 형식 항목이 전부 검색돼야 1).
  - 채점할 때는 검색한 형식의 `document_id`(`-narrative` / `-table`) 항목만 골라 쓴다.
  - `hard`: 그 문장의 flags(`multi_rx_sentence`, `shared_attribute`, `prior_reference`)가 하나라도 있으면 `true`. 경계 라벨(5장)과는 별개다.
  - 어려운 평가셋: 형식별로, 그 형식 항목 중 `hard: true`가 하나라도 있는 질문.
- `distractor_rx_ids`: 정답처럼 보이지만 아닌 처방 id (같은 약의 이전·이후 처방, 교체 전 약 등). 없으면 빈 목록. 평가 코드만 사용.

## 3. 청크 (모든 청킹 방법 공통 출력 형식)

Fixed-size, Structure-aware, Simple Rule(R0), 규칙 기반(B안), 학습 기반(A안) 모두
동일한 출력 스키마를 사용해야 비교/평가가 가능하다.

```json
{
  "chunk_id": "C001",
  "patient_id": "P001",
  "document_id": "P001-narrative",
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
| `question_type` | 질문 유형 (유형별 집계용) |
| `doc_format` | 검색한 문서 형식 (`narrative` / `table`). 채점은 이 형식의 근거만 사용 |
| `k` | Top-K 값. 한 질문이 K마다 한 줄씩 들어간다 |
| `hard` | 그 형식 근거 중 hard가 하나라도 있으면 1 (어려운 평가셋) |
| `has_distractor` | `distractor_rx_ids`가 있으면 1. 혼입률은 이 값이 1인 질문만 분모로 쓴다 |
| `answer_match` | `exact`(정답 하나만 답함) / `contains`(정답과 다른 값을 같이 말함) / `wrong`. `answer_correct`는 `exact`만 1 |

판정 기준 (`evaluate_retrieval.py`, `evaluate_answers.py` 모듈 설명에 자세히 있음)
- 근거 span이 검색됐다 = 같은 문서의 검색 청크들 `source_spans` 합집합이 span을 **빈틈없이** 덮는다. 일부만 걸치면 미검색 (값이 잘릴 수 있으므로).
- 혼입 = distractor 근거 span과 **조금이라도** 겹침. 정답 근거와 위치가 같은 span은 제외.
- 답변 채점은 정답과 같은 종류의 값(용량/횟수/약 이름/중단)만 뽑아 `normalize.py`로 정규화한 뒤 비교한다. 답변 생성 프롬프트는 "값만 짧게" 답하도록 하는 것을 권장 (여러 값을 말하면 `contains`로 오답 처리).

## 5. 경계 학습 샘플 (`data/interim/boundary_labels.jsonl`, A안)

`src/preprocess/make_boundary_labels.py`가 생성하는, 경계 분류 모델(`src/models/train_boundary.py`)
학습용 인접 문장 쌍 샘플. `label`이 `ambiguous`인 샘플은 학습에 쓰지 않고
`data/interim/boundary_labels_ambiguous.jsonl`에 따로 저장한다.
ambiguous 샘플은 최종 평가에서 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.

```json
{
  "sample_id": "P001-narrative-S03-S04",
  "patient_id": "P001",
  "sentence_1": "암로디핀 5mg을 1일 1회 아침 식후로 복용한다.",
  "sentence_2": "30일분을 처방하였다.",
  "label": "0"
}
```

필드 설명:
- `sentence_1`, `sentence_2`: 문서(`data/synthetic/records.jsonl`의 `text`)에서 인접한 두 문장.
  라벨 판단에는 `data/gold/record_spans.jsonl`의 `sentences`(`rx_ids`, `kind`, `flags`)를 사용하지만,
  그 값 자체는 문장 텍스트에 포함하지 않는다 (정답 누출 방지).
- `label`: `"0"`(경계 아님), `"1"`(경계), `"ambiguous"` 중 하나. 아래 판단 순서로 정한다.

경계 라벨 판단 순서 (팀 동의, `docs/project_context.md` 7장·`make_boundary_labels.py`와 같은 내용):
`record_spans.jsonl`의 `sentences`에서 이웃한 두 문장(앞 A, 뒤 B)을 비교하고, 위에서부터 처음 맞는 규칙 하나만 적용한다.

1. 진료일이 바뀌는 곳(B가 새 방문의 날짜 문장) → `1`
2. 같은 진료일 안에서 처방 목록(`rx_ids`)이 빈 문장(날짜·진단·표형 `처방:` 줄)이 걸린 경계 → `0`. 빈 문장은 집합 비교에 넣지 않는다
3. B가 `prior_reference`이고 A와 `rx_ids`가 다름 → `ambiguous` (반드시 4번보다 먼저 확인: 집합 비교가 먼저 "안 겹침 → 1"로 끝내 버리지 않게)
4. A와 B의 `rx_ids`를 집합으로 비교: 같으면 `0` / 하나도 안 겹치면 `1` / 일부만 겹치면 `ambiguous`

- flags(`shared_attribute`, `multi_rx_sentence`, `prior_reference`)는 라벨 판단과 별개로 그대로 유지한다 (질문 hard 표시·오류 분석용). 다중 처방·공통 속성 문장도 위 집합 비교로 판단한다.
- `ambiguous`는 이진 분류 학습에서 제외하고, 최종 평가에서는 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.
- 같은 방문의 두 번째 이후 청크에는 날짜 문장이 없다. 날짜 연결은 A2(날짜·약물 정보 추가)나 청크 메타데이터 머리말에서 다룬다.
- 현재 데이터는 위 규칙으로 ambiguous가 0개다. 어려운 평가셋은 경계 라벨이 아니라 질문의 hard 표시(근거 span에 flags가 있는 질문)로 구성한다. 진짜 애매한 경계는 필요하면 2주차에 held_out 템플릿으로 추가 검토.
