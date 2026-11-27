# 프로젝트 맥락 (MediLog)

팀원과 Claude Code가 작업을 시작하기 전에 먼저 읽는 문서. 결정 사항이 바뀌면 이 문서를 같이 고친다.

## 1. 연구 주제: 처방 관계 보존 청킹

의료 처방 기록 RAG에서 문서를 청크로 나눌 때 **약물명·용량·복용 횟수·진료 날짜의 관계가 끊기지 않게** 하는 청킹 방법을 연구한다.

- 문제: 고정 길이로 자르면 "암로디핀"과 "10mg", "2026-09-03"이 서로 다른 청크로 갈라져서, 검색된 청크만으로는 "지금 몇 mg을 먹는지"에 답할 수 없거나 다른 약·다른 날짜의 값을 잘못 연결한다(오연결).
- 데이터: 실제 환자 정보 대신 규칙과 난수로 만든 가상 환자 기록을 쓴다 (`README.md`의 "데이터 파이프라인" 참고). 현재 200명(일반 100명 + 긴 기록 100명), 문서 400개.

## 2. A안 확정 (2026-11-18)

학습 기반 청킹(A안)을 진행하기로 확정했다.

- 모델: KLUE-RoBERTa(`klue/roberta-base`, `configs/default.yaml`의 `boundary_model.backbone`)로 **경계 분류**를 학습한다. 문서의 각 위치가 청크 경계인지 분류한다.
- 실험 단계: A0~A3 (청킹 계획서 6.5절)
  - A0: 인접한 두 문장만 입력으로 경계 분류 (기본 모델)
  - A1: 앞뒤 주변 문맥 문장을 입력에 추가 (문맥 이해 효과 확인)
  - A2: 원문에서 추출한 날짜·약물 정보를 입력에 추가 (관계 정보 활용 효과 확인)
    - 정답 JSON의 처방 ID나 속성은 모델 입력에 절대 넣지 않는다
  - A3: 새 모델 학습이 아니라, A2 모델의 경계 확률로 청크를 만드는 추론 단계 최적화
    - 경계 임계값과 최대 청크 크기를 Validation에서 고른다
    - Test 결과를 본 뒤에는 임계값과 크기를 다시 바꾸지 않는다
- 학습 설정 (6.4절): KLUE-RoBERTa-base, 이진 분류, Cross-Entropy, AdamW, lr 2e-5/3e-5, 최대 5 epoch, batch 8/16, 모델 선택 기준은 Validation Boundary F1
- 경계 라벨: `0` / `1` / `ambiguous`
  - `1`: 경계, `0`: 경계 아님
  - `ambiguous` (6.3절 ④, 6.8절, 14.2절)
    - 대상: 앞 문장과 다른 처방을 가리키는 이전 처방 참조 문장, 앞뒤 문장의 처방 목록이 일부만 겹치는 경계 (판단 순서는 7장)
    - 0이나 1로 억지로 라벨링하지 않고 ambiguous로 따로 관리한다
    - 이진 분류 학습에서는 제외한다
    - 최종 평가에서는 제외하지 않고 "어려운 평가 집합"으로 따로 보고한다
    - 문장 경계 분류는 한 문장 안의 여러 처방을 나눌 수 없다는 한계가 있다. 파일럿에서 빈도(`multi_rx_sentence` flag가 붙은 문장 수, ambiguous 비율로는 잴 수 없음)와 오류율을 재고, 영향이 크면 구절 단위 분할을 검토한다 (처음부터 필수 범위는 아님)
- Ablation (6.6절): 주변 문맥 제거 / 날짜 정보 제거 / 약물 정보 제거 / 임계값 조정 제거 → Boundary F1, 관계 완전성, 최종 답변 정확도 변화 분석
- 라벨 재료: `data/gold/record_spans.jsonl`의 `sentences`(문장 위치, 방문, rx_ids, kind, flags). 경계 라벨 생성 코드만 이 파일을 읽는다.
  - flags (`docs/schemas.md` 1장): `shared_attribute`(공통 속성), `multi_rx_sentence`(한 문장 다중 처방), `prior_reference`(이전 처방 참조 문장)

## 3. 비교 기준 (청킹 방법)

`configs/default.yaml`의 `chunking.methods`와 `src/chunking/`의 모듈이 1:1로 대응한다.

| 방법 | 모듈 | 설명 |
| --- | --- | --- |
| Fixed-size | `fixed_chunker.py` | 토큰 길이 고정. 크기 후보 64/128/256/512/1024 |
| Structure-aware | `structure_chunker.py` | 문서 구조(방문, 줄, 문장) 기준 |
| Simple Rule (R0) | `simple_rule_chunker.py` | 처방 1건 = 청크 1개 |
| 규칙 기반 (B안) | `rule_chunker.py` | R1 약+속성 / R2 날짜 연결 / R3 과거-현재 연결 |
| 학습 기반 (A안) | `learned_chunker.py` | KLUE-RoBERTa 경계 분류 |

## 4. 지표

질문(`qid`) 단위로 계산하고 청킹 방법별로 모은다 (`docs/schemas.md` 4장).

| 지표 | 의미 |
| --- | --- |
| Evidence Recall@K | 정답 값 문장이 Top-K(1/3/5) 검색 결과에 하나라도 들어 있는가 |
| 관계 완전성 (relation_complete) | 질문별 필수 근거(정답 값·약 이름·이전/현재 관계·날짜)가 **전부** 검색 결과에 들어 있는가 |
| 혼입 (distractor_contamination) | 정답처럼 보이는 오답 처방(`distractor_rx_ids`)이 섞였는가 |
| 검색 토큰 수 (retrieved_token_count) | Top-K 청크의 토큰 수 합 (비용) |
| 답변 정확도 (answer_correct) | 생성 답변이 정답과 일치하는가 (엄격·관대 정확도 함께 보고) |
| 오연결 (mislink_error) | 오답이면서 같은 약의 다른 시점 처방(`distractor_rx_ids`) 값을 답했는가. distractor가 있는 질문만 분모 |

## 5. 역할

| 역할 | 담당 영역 |
| --- | --- |
| 역할1 | 데이터 생성 (가상 환자/진료 기록) |
| 역할2 | 질문·평가 데이터 생성 |
| 역할3 | 검색·기본 RAG |
| 역할4 | R0 기준선 + A안 경계 라벨 생성(record_spans.jsonl의 sentences 사용) + ambiguous 비율 측정 + GPU 확인 |

담당자 이름은 `README.md`의 역할 분담 표에 적는다.

## 6. 현재 진행 상황 (2026-11-27 기준)

- 데이터 규모 (PR #10으로 main 머지됨)

  | 그룹 | 환자 | 방문 | 처방 | 서술형 평균 토큰 | 표형 평균 토큰 |
  | --- | --- | --- | --- | --- | --- |
  | `standard` (방문 3~6회) | 100 | 448 | 1,756 | 521 | 471 |
  | `long` (방문 8~12회) | 100 | 974 | 3,898 | 1,137 | 1,030 |
  | 합계 | 200 | 1,422 | 5,654 | | |

  - 토큰 수는 KURE-v1 토크나이저 기준 (특수 토큰 제외). `long` 서술형 100개 중 76개가 1000토큰 초과.
  - 실제 상태 비율 (이전 처방 기준, 설정 0.40/0.20/0.20/0.20): maintain 0.47 / dose_change 0.18 / drug_switch 0.12 / stop 0.23. drug_switch는 같은 계열 약이 2~3개뿐이라 설정보다 낮다.
  - 서술형 flag 문장: `multi_rx_sentence` 165 / `shared_attribute` 30 / `prior_reference` 221 (예전 30명: 14/6/20). 처방 대비 비율은 예전보다 낮다.
  - 분할: 그룹별 층화 70/15/15 → train 140 / val 30 / test 30 (각 split에 두 그룹이 반씩)
- 완료 (main 머지됨)
  - 약물 목록 30종, 가상 환자·문서 생성과 검사 (`generate_patients.py`, `render_records.py`, `validate_records.py`)
  - 평가 질문 생성 (`generate_questions.py`) — 현재 `questions.jsonl`은 예전 30명 기준 90개
  - 정규화 중 날짜·용량·횟수 (`normalize.py`)
  - Fixed-size 청킹, 임베딩·인덱스·검색, RAG 답변 생성, 검색·답변 평가 (`src/retrieval/`, `src/evaluation/`)
  - A안 경계 라벨 생성, R0, 공통 문장 분리 함수 (PR #9, `feat/boundary-labels`). 200명 데이터 기준 경계 샘플 19,623개 (1: 10,728 / 0: 8,895 / ambiguous: 0)
  - 가상 환자 200명·2그룹, 그룹별 층화 환자 단위 분할 (PR #10, `feat/data-200`)
- 진행 중
  - 200명 기준 평가 질문 다시 생성 (`feat/questions-200`, 역할2)
- 아직 안 함 (뼈대만 있음)
  - 텍스트 정규화 중 `normalize_text`
  - Structure-aware·규칙 기반(B안)·학습 기반(A안) 청킹, A안 학습 (`train_boundary.py`), 오류 분석 (`analyze_errors.py`)
- 200명 데이터로 바꾼 뒤 해야 할 일 (각 담당이 후속 갱신)
  - 평가 질문 다시 생성 (환자당 3개 → 600개, `feat/questions-200`)
  - 인덱스 다시 생성 (전체 토큰 약 13배)
  - 데이터 개수를 숫자로 박아 둔 테스트 갱신 (`tests/test_full_index.py`, `tests/test_make_boundary_labels.py`)

## 7. 팀 결정 (2026-11-18)

- 약물 목록 30종 확정 (`configs/drug_list.csv`)
- 서술형 문서가 주 실험, 표형 문서는 보조 실험. 두 형식은 섞지 않고 형식별로 따로 검색한다.
- "현재" = 마지막 방문 기준. 마지막 방문에서 중단된 약은 "중단", 교체된 약은 새 약이 현재 약이다.
- 정답은 정규화된 값으로 저장하고, 채점도 정규화 값끼리 비교한다.
- 질문은 환자당 3개.
- 중단 여부(`stop`) 질문은 정답 `중단`과 `복용 중`을 같은 수로 섞는다 (전부 `중단`이면 찍어도 맞으므로, 2026-11-21).
- 근거는 질문별 필수 근거(`required_evidence_spans`)와 처방 전체 근거(`gold_evidence_spans`)로 나누고, 공식 검색 지표는 필수 근거 기준 (2026-11-21).
- AI-Hub 공식 자료(71874) 검색은 이후 확장 범위로 미룬다.
- 가상 환자 데이터 확장 (2026-11-24)
  - 200명 = `standard` 100명(방문 3~6회) + `long` 100명(방문 8~12회). 첫 진료일은 2024년부터 허용. 생성 설정은 모두 `configs/default.yaml`의 `patient_generation`에 둔다 (`--n` 옵션 없음).
  - 상태 전이 확률은 maintain 0.40 / dose_change 0.20 / drug_switch 0.20 / stop 0.20. 불가능한 상태는 빼고 나머지 비율로 다시 뽑는다. drug_switch가 0.20에 못 미쳐도 괜찮고, 스키마 규칙("빠진 약은 다시 나오지 않음")은 바꾸지 않는다.
  - 모든 환자는 stop 또는 drug_switch를 한 번 이상 가진다.
  - 2번째 방문부터는 복용 중인 약이 2~4개(방문마다 무작위)보다 적으면 신규 약으로 채운다 (긴 기록에서 약이 줄어들지 않게).
  - 그룹(`group`)은 정답 파일에만 남긴다. 분할은 그룹별로 층화하고, 분할 코드만 예외로 `patients.jsonl`의 `patient_id`·`group`을 읽는다 (CLAUDE.md).
- A안 경계 라벨
  - 판단 순서 (팀 동의, `docs/schemas.md` 5장·`make_boundary_labels.py`와 같은 내용): `record_spans.jsonl`의 `sentences`에서 이웃한 두 문장(앞 A, 뒤 B)을 비교하고, 위에서부터 처음 맞는 규칙 하나만 적용한다.
    1. 진료일이 바뀌는 곳(B가 새 방문의 날짜 문장) → `1`
    2. 같은 진료일 안에서 처방 목록(`rx_ids`)이 빈 문장(날짜·진단·표형 `처방:` 줄)이 걸린 경계 → `0`. 빈 문장은 집합 비교에 넣지 않는다
    3. B가 `prior_reference`이고 A와 `rx_ids`가 다름 → `ambiguous` (반드시 4번보다 먼저 확인: 집합 비교가 먼저 "안 겹침 → 1"로 끝내 버리지 않게)
    4. A와 B의 `rx_ids`를 집합으로 비교: 같으면 `0` / 하나도 안 겹치면 `1` / 일부만 겹치면 `ambiguous`
  - flags(`shared_attribute`, `multi_rx_sentence`, `prior_reference`)는 라벨 판단과 별개로 그대로 유지한다 (질문 hard 표시·오류 분석용). 다중 처방·공통 속성 문장도 위 집합 비교로 판단한다.
  - `ambiguous`는 이진 분류 학습에서 제외하고, 최종 평가에서는 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.
  - 같은 방문의 두 번째 이후 청크에는 날짜 문장이 없다. 날짜 연결은 A2(날짜·약물 정보 추가)나 청크 메타데이터 머리말에서 다룬다.
  - 현재 데이터(200명)는 위 규칙으로 ambiguous가 0개다. 어려운 평가셋은 경계 라벨이 아니라 질문의 hard 표시(근거 span에 flags가 있는 질문)로 구성한다. 진짜 애매한 경계는 필요하면 2주차에 held_out 템플릿으로 추가 검토.
  - 이전 값과 현재 값을 한 문장에 함께 쓴 문장(예: "20mg에서 40mg으로 증량하였다") → 이전 처방 참조가 아니라 일반 처방 문장
  - 완료 (PR #9): R0(`simple_rule_chunker.py`)는 offsets 인자 없이 원문 텍스트만 입력으로 쓴다. 경계 라벨 생성과 추론은 공통 문장 분리 함수(`src/chunking/sentence_splitter.py`) 하나를 쓰고, gold 문장 경계와의 일치율은 서술형·표형 모두 100% (`evaluate_sentence_split.py`).
- 머지·평가 진행 (2026-11-26~27)
  - 머지 순서: 데이터 PR을 먼저 머지하고, 질문(`feat/questions-200`)·인덱스·테스트는 각 담당이 후속으로 갱신한다.
  - R0 정의(처방 1건 = 청크 1개)는 유지한다. 날짜를 뺀 관계 완전성을 보조 지표로 함께 보고한다 (역할2가 평가 코드에 추가).
  - 질문·인덱스를 200명 기준으로 갱신하기 전까지는 확장 데이터로 검색·RAG 평가를 하지 않는다.
  - 어려운 평가셋: test split의 서술형 hard 질문이 2개뿐이라 보고 방식을 논의 중 (미정).
  - 노션 블록 제한 때문에 공통 규칙의 최신 기준은 이 문서와 `CLAUDE.md`로 한다.
