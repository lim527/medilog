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
  "group": "standard",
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
- `group`: 환자 그룹. `configs/default.yaml`의 `patient_generation.groups`에 정의된 이름 중 하나.

  | 값 | 방문 횟수 | 인원 | 목적 |
  | --- | --- | --- | --- |
  | `standard` | 3~6회 | 100명 | 일반 그룹 |
  | `long` | 8~12회 | 100명 | 긴 기록 그룹 (서술형 문서 약 1000토큰 이상) |

  그룹은 환자 ID와 무관하게 섞어서 배정한다 (ID만 보고 그룹을 알 수 없음). 정답 파일에만 있고 문서 본문(`records.jsonl`)에는 넣지 않는다. 평가에서 그룹별 지표를 볼 때, 분할 코드가 층화할 때 쓴다.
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

## 1-2. 환자 단위 분할 (`data/splits/patient_split.json`)

`src/preprocess/split_dataset.py`가 만든다. 모든 작업자가 이 파일 하나를 공통으로 쓴다 (각자 다시 분할하지 않음).

```json
{
  "seed": 42,
  "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
  "train": ["P001", "P003", "..."],
  "val": ["P002", "..."],
  "test": ["P005", "..."]
}
```

필드 설명:
- `seed`, `ratios`: 분할에 쓴 `configs/default.yaml`의 `seed`, `split.ratios` (어떤 설정으로 만든 파일인지 확인용).
- `train` / `val` / `test`: 환자 id 목록 (정렬됨). 세 목록은 서로 겹치지 않고, 합치면 `patients.jsonl`의 전체 환자와 같다.
- 층화: `patients.jsonl`의 `group`별로 따로 섞고 같은 비율로 나눈다. 그룹마다 train = round(n × 0.7), val = round(n × 0.15), 나머지는 test (현재 그룹별 100명 → 70/15/15, 전체 140/30/30).
- `group`은 이 파일에 넣지 않는다 (청킹·검색 쪽 코드도 이 파일을 읽으므로). 분할 코드는 CLAUDE.md 예외 규칙에 따라 `patients.jsonl`에서 `patient_id`와 `group`만 읽는다.
- 읽기: `split_dataset.load_splits(paths.splits_dir)` → `{"train": [...], "val": [...], "test": [...]}`.

## 2. 평가 질문 (`data/evaluation/questions.jsonl`)

`src/preprocess/generate_questions.py`가 만든다. 경로는 `configs/default.yaml`의 `paths.questions`.

```json
{
  "qid": "P005-Q1",
  "patient_id": "P005",
  "question": "와파린 용량 바뀌기 전에는 얼마나 먹었어요?",
  "question_type": "dose_history",
  "answer": "2mg",
  "gold_rx_ids": ["P005-V2-R2"],
  "gold_evidence_spans": [
    {"document_id": "P005-narrative", "start": 399, "end": 416, "hard": false},
    {"document_id": "P005-narrative", "start": 417, "end": 432, "hard": true},
    {"document_id": "P005-narrative", "start": 433, "end": 452, "hard": false},
    {"document_id": "P005-table", "start": 321, "end": 349, "hard": false}
  ],
  "required_evidence_spans": [
    {"document_id": "P005-narrative", "start": 301, "end": 312, "hard": false, "roles": ["date"]},
    {"document_id": "P005-narrative", "start": 399, "end": 416, "hard": false, "roles": ["drug", "relation"]},
    {"document_id": "P005-narrative", "start": 417, "end": 432, "hard": true, "roles": ["value"]},
    {"document_id": "P005-table", "start": 233, "end": 243, "hard": false, "roles": ["date"]},
    {"document_id": "P005-table", "start": 321, "end": 349, "hard": false, "roles": ["value"]}
  ],
  "distractor_rx_ids": ["P005-V3-R2"]
}
```
(서술형 처방 전체 근거 3문장: "와파린은 5mg으로 증량하였다." / "이전에는 2mg 복용하였다."(prior_reference → hard) / "1일 1회 복용은 그대로 유지한다."
 → 필수 근거에서는 셋째 문장이 빠지고, 그 방문 날짜 "2026년 7월 7일"이 들어간다.)

필드 설명:
- `question`: 환자 말투 질문. 청킹·검색 쪽으로는 이 문장만 넘긴다. 정답 값(용량 숫자, 바꾼 약 이름 등)은 넣지 않는다. 용량 질문에는 단위(mg 등)도 쓰지 않는다 (정답이 mcg인 약이 있음).
- `question_type`: 아래 5종 중 하나. "지금"은 환자의 마지막 방문 기준이다.

  | 코드 | 묻는 것 | `answer` 예 |
  | --- | --- | --- |
  | `current_dose` | 현재 용량 | `10mg` |
  | `dose_history` | 용량이 바뀌기 전 용량 (용량이 한 번만 바뀐 약) | `20mg` |
  | `frequency` | 현재 하루 복용 횟수 | `2회/일`, `필요시` |
  | `stop` | 이 약을 지금도 먹는지 (중단 여부) | `중단` 또는 `복용 중` |
  | `drug_switch` | 같은 계열로 바꾼 뒤 지금 먹는 약 | `로사르탄` |

  `stop`은 정답이 전부 `중단`이면 검색 없이 찍어도 맞으므로, 마지막 방문까지 계속 처방된 약(이전 방문부터 이어진 약)을 **같은 질문 문장**으로 물어 정답이 `복용 중`인 질문을 같은 수만큼 넣는다. 파일럿 90개 기준 `중단` 24 / `복용 중` 24. 200명(600개)에서는 분할(train/val/test)마다 따로 배분해 각 분할에서 두 수가 같다 (train 112/112, val 24/24, test 23/23).

- `answer`: `normalize.py`로 정규화한 값 (용량 `normalize_dose_unit`, 횟수 `normalize_frequency`). 채점도 생성 답변을 같은 함수로 정규화한 뒤 비교한다. 교체 전 약을 "지금" 기준으로 물으면 정답은 `중단`이다.
- `gold_rx_ids`: 정답을 뒷받침하는 처방 id 목록.
- `gold_evidence_spans`: **처방 전체 근거**. 정답 처방에 연결된 문장을 서술형·표형 문서 모두에서 전부 넣는다. 각 항목은 `document_id`, 원문 기준 `start`/`end`, `hard`.
  - 질문과 직접 관련 없는 문장(예: 이전 용량 질문의 "1일 1회 복용은 그대로 유지한다.")도 들어가므로 공식 지표에는 쓰지 않는다. 참고 지표 `rx_evidence_complete`와 혼입 판정(정답과 같은 위치 제외)에만 쓴다.
- `required_evidence_spans`: **질문별 필수 근거**. 이 질문에 답하는 데 꼭 필요한 문장만 형식별로 넣는다. 각 항목에 `roles`(아래 중 하나 이상)가 붙는다.

  | role | 뜻 |
  | --- | --- |
  | `value` | 정답 값이 적힌 문장 (용량 / 횟수 표현 / 중단 문장 / 새 약 이름 / 복용 중인 약의 마지막 방문 문장) |
  | `drug` | `value` 문장에 약 이름이 없을 때, 같은 처방에서 약 이름이 적힌 문장 |
  | `relation` | 이전 용량 질문이면 바뀐 뒤 용량 문장, 약 교체 질문이면 교체 전 약 이름 문장 (`value` 문장에 이미 같이 있으면 생략) |
  | `date` | 그 처방이 나온 방문의 날짜 (`record_spans.jsonl`의 `date_spans`) |

  - Recall@K: `value` 문장을 하나라도 덮으면 1 (날짜 줄만 찾은 것은 정답으로 보지 않음).
  - 관계 완전성(`relation_complete`): 그 형식의 필수 근거가 전부 덮이면 1.
  - 날짜 제외 관계 완전성(`relation_complete_no_date`, 보조): `roles`가 `["date"]`뿐인 span을 빼고 나머지가 전부 덮이면 1.
  - `hard`: 그 문장의 flags(`multi_rx_sentence`, `shared_attribute`, `prior_reference`)가 하나라도 있으면 `true`. 날짜는 항상 `false`. 경계 라벨(5장)과는 별개다.
  - 어려운 평가셋: 형식별로, 그 형식 **필수 근거** 중 `hard: true`가 하나라도 있는 질문 (질문에 필요 없는 문장의 flags가 난이도에 끼어들지 않게).
- `distractor_rx_ids`: 정답처럼 보이지만 아닌 처방 id (같은 약의 이전·이후 처방, 교체 전 약 등). 없으면 빈 목록. 평가 코드만 사용. 오연결 판정의 기준이다 (4장).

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

검색/답변 평가 결과를 **(`qid`, `chunk_method`, `doc_format`, `k`)** 단위로 한 줄씩 기록하는 CSV.
같은 질문이라도 청킹 방법·문서 형식·K에 따라 검색 결과와 답변이 달라지므로 이 4개를 함께 키로 쓴다 (역할3과 합의, 2026-11-21).
`src/evaluation/evaluate_retrieval.py`의 행과 `evaluate_answers.py`의 행을 `join_with_retrieval()`로 이 4개 키로 합쳐서 만든다.

### 생성 답변 파일 (역할3 RAG 출력 → 역할2 답변 평가 입력)

jsonl 한 줄 = 한 질문 × 한 실험 조건.

```json
{"qid": "P001-Q1", "chunk_method": "rule_based", "doc_format": "narrative", "k": 5,
 "retrieved_chunk_ids": ["C012", "C003", "C027", "C030", "C001"], "answer": "160mg입니다."}
```

- `chunk_method`: `configs/default.yaml`의 방법 이름. fixed는 크기까지 붙인다 (`fixed_256`). **청크에서 읽지 않고 실행 설정값을 그대로 적는다** (검색 결과가 0개여도 값이 남아야 하므로).
- `doc_format`: `narrative` / `table`. `k`: 정수 (1, 3, 5).
- `retrieved_chunk_ids`: 검색 순위 순서의 목록. 결과가 없으면 빈 목록 `[]`. 오연결(확정) 판정과 오류 분석에 쓴다.
- 평가 코드 검사: 키 4개가 없거나, 같은 키가 두 번 나오거나, 어떤 조건에서 빠진 질문이 있거나, `retrieved_chunk_ids`가 목록이 아니면 에러.

| 필드 | 설명 |
| --- | --- |
| `qid` | 평가 질문 id (평가 질문 스키마의 `qid`) |
| `patient_id` | 환자 id |
| `chunk_method` | 이 행이 어떤 청킹 방법의 결과인지 (`fixed_256`, `structure_aware`, `simple_rule`, `rule_based`, `learned` 등). 실행 설정값 그대로 |
| `retrieved_chunk_ids` | 검색된 Top-K 청크 id 목록, 검색 순위 순서 (평가 코드에서는 목록, CSV로 쓸 때 `"C001;C004;C010"`처럼 `;`로 이어 붙임. 결과 없으면 빈 값) |
| `retrieved_token_count` | 검색된 Top-K 청크 전체의 토큰 수 합 (`compute_retrieved_context_token_count` 결과) |
| `evidence_recall` | 필수 근거 중 정답 값 문장(`roles`에 `value`)이 검색 결과에 하나라도 포함되면 1, 아니면 0 (`compute_recall_at_k`의 질문 단위 값) |
| `relation_complete` | 관계 완전성: 필수 근거(`required_evidence_spans`)가 전부 포함되면 1, 아니면 0 (`compute_relation_completeness`) |
| `relation_complete_no_date` | 보조 지표: 날짜 역할만 가진 필수 근거(`roles == ["date"]`)를 뺀 나머지가 전부 포함되면 1 (`compute_relation_completeness(..., exclude_date=True)`). 날짜 문장이 처방과 다른 청크로 분리되는 R0 같은 방법은 Top-K에 날짜 청크가 함께 검색되지 않으면 `relation_complete`가 0이 되므로 추가했고, 모든 청킹 방법에 똑같이 계산해 `relation_complete` 옆에 함께 보고한다. 이 필드가 없는 예전 결과 행을 집계하면 요약값은 `None`(미산출) (2026-11-27) |
| `rx_evidence_complete` | 참고용: 처방 전체 근거(`gold_evidence_spans`)가 전부 포함되면 1 |
| `distractor_contamination` | 혼입: 검색 결과에 `distractor_rx_ids` 근거가 포함되면 1, 아니면 0 (`compute_distractor_contamination`) |
| `generated_answer` | 생성된 답변 문자열 |
| `answer_correct` | 생성된 답변이 정답과 일치하면 1, 아니면 0 (`is_answer_correct`) |
| `mislink_error` | 처방 오연결: 오답이면서 답한 값이 이 질문의 distractor 처방(같은 약의 다른 시점 처방, 교체 전 약) 값과 일치하면 1 (`is_mislink_error`). 중단 질문에 "복용 중"이라고 답한 경우, 교체 질문에 교체 전 약을 지금도 먹는다고 답한 경우도 1. 오연결률은 `has_distractor`=1인 질문만 분모 |
| `mislink_confirmed` | 오연결(확정): `mislink_error`=1이면서 원인 distractor 처방의 문장이 실제로 검색 청크에 들어 있었으면 1 (`is_mislink_confirmed`). 검색 결과가 없으면 빈 값 |
| `abstained` | 답변이 "확인할 수 없습니다"처럼 판단을 멈춘 경우 1 (오답으로 채점하되 따로 집계) |
| `question_type` | 질문 유형 (유형별 집계용) |
| `doc_format` | 검색한 문서 형식 (`narrative` / `table`). 채점은 이 형식의 근거만 사용 |
| `k` | Top-K 값. 한 질문이 K마다 한 줄씩 들어간다 |
| `hard` | 그 형식 근거 중 hard가 하나라도 있으면 1 (어려운 평가셋) |
| `has_distractor` | `distractor_rx_ids`가 있으면 1. 혼입률·오연결률은 이 값이 1인 질문만 분모로 쓴다 |
| `answer_match` | `exact`(정답 하나만 답함) / `contains`(관계 서술 답변: 정답과 다른 시점 값을 같이 말함, 예: "160mg에서 80mg으로") / `wrong`. `answer_correct`(엄격 정확도)는 `exact`만 1, 관대 정확도는 `contains`도 정답. 두 정확도를 함께 보고한다. `contains`는 오연결로 세지 않는다 |

판정 기준 (`evaluate_retrieval.py`, `evaluate_answers.py` 모듈 설명에 자세히 있음)
- 근거 span이 검색됐다 = 같은 문서의 검색 청크들 `source_spans` 합집합이 span을 **빈틈없이** 덮는다. 일부만 걸치면 미검색 (값이 잘릴 수 있으므로).
- 혼입 = distractor 근거 span과 **조금이라도** 겹침. 정답 근거와 위치가 같은 span은 제외.
- 복용 상태(`stop`) 답변은 중단 / 복용 중 / 모름으로 판정한다. 순서: 모름("확인할 수 없") → 중단 부정("중단되지 않았", → 복용 중) → 중단("중단", "멈췄", "종료", "처방하지 않") → 복용 중("계속", "유지"). 테스트: `tests/test_evaluation.py`.
- 답변 채점은 정답과 같은 종류의 값(용량/횟수/약 이름/복용 상태)만 뽑아 `normalize.py`로 정규화한 뒤 비교한다. 답변 생성 프롬프트는 "값만 짧게" 답하도록 하는 것을 권장 (여러 값을 말하면 `contains`로 오답 처리).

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
  "label": "0",
  "document_id": "P001-narrative",
  "format": "narrative",
  "span_1": [120, 150],
  "span_2": [151, 163],
  "rule": "same_rx",
  "kinds": ["prescription", "prescription"],
  "flags_1": [],
  "flags_2": []
}
```

필드 설명:
- 학습 입력은 `sentence_1`, `sentence_2`뿐이다. `document_id` 이후 필드는 분석용 메타 필드로, 모델 입력에 넣지 않는다.
  - `sample_id`: `{document_id}-S{앞 문장 번호}-S{뒤 문장 번호}` (문장 번호는 문서 안 1부터)
  - `span_1`, `span_2`: 두 문장의 원문 문자 위치 `[start, end]` (경계 위치 = `span_2[0]`)
  - `rule`: 라벨을 정한 규칙. `visit_change`(1번→1), `non_rx_sentence`(2번→0, 날짜·진단·머리말 경계), `prior_reference_other_rx`(3번→ambiguous), `same_rx`/`disjoint_rx`/`partial_overlap_rx`(4번→0/1/ambiguous). 머리말 제외 Boundary F1은 `rule != "non_rx_sentence"`로 거른다. 같은 방문 안에서 처방이 없는 문장(날짜·진단·표형 `처방:` 줄)이 걸린 쌍만 빠지고, 방문이 바뀌는 쌍(`visit_change`)은 남는다.
  - `kinds`, `flags_1`, `flags_2`: 두 문장의 `kind`와 `flags` (오류 분석·hard 집계용)
- `sentence_1`, `sentence_2`: 문서(`data/synthetic/records.jsonl`의 `text`)에서 인접한 두 문장. 공통 문장 분리 함수(`src/chunking/sentence_splitter.py`, 방법은 `configs/default.yaml`의 `chunking.sentence_splitter`)로 나눈 원문 그대로다. 라벨 생성·학습·추론이 같은 함수를 쓴다. gold 문장과의 일치율은 `python -m src.evaluation.evaluate_sentence_split`로 잰다.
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
