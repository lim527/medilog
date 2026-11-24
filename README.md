# MediLog

의료 처방 기록 RAG에서 약물명·용량·복용 횟수·진료 날짜의 관계가 끊기지 않게 청킹하는 방법을 연구하는 팀 프로젝트.

> 이 데이터는 임상적 타당성을 검증하지 않은 연구용 가상 데이터다. 실제 진료·복약 판단에 사용하지 않는다.

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
```

## 데이터 준비

이 저장소에는 AI-Hub 원본 데이터가 포함되어 있지 않다 (재배포 금지). 각자 AI-Hub에서 직접 받아서 아래 경로에 넣는다.

- `data/raw/71874` — 국문 원천 (공식 자료 검색용)
- `data/raw/71762` — 질문 말투 참고용
- `data/raw/71875` — 서술형 QA

## 데이터 파이프라인

가상 환자 데이터는 아래 순서로 만든다. 경로와 시드(42)는 모두 `configs/default.yaml`에서 읽는다.

```
configs/drug_list.csv → generate_patients.py → render_records.py → validate_records.py → split_dataset.py
```

| 단계 | 실행 명령 | 출력 |
| --- | --- | --- |
| 1. 약물 목록 | (직접 편집) | `configs/drug_list.csv` |
| 2. 가상 환자 생성 | `python -m src.preprocess.generate_patients` (환자 수 옵션 없음, config의 그룹 인원을 따름) | `data/gold/patients.jsonl` |
| 3. 문서 변환 | `python -m src.preprocess.render_records` | `data/synthetic/records.jsonl`, `data/gold/record_spans.jsonl` |
| 4. 검사 | 2·3단계 실행 중 자동 호출 (`validate_patients`, `validate_rendered`) | 실패 시 오류 목록과 함께 중단 |
| 5. 환자 단위 분할 | `python -m src.preprocess.split_dataset` | `data/splits/patient_split.json` |

- 환자 수와 생성 규칙은 `configs/default.yaml`의 `patient_generation`에서 정한다. 현재 200명 = `standard` 100명(방문 3~6회) + `long` 100명(방문 8~12회), 문서 400개(환자당 서술형·표형 1개씩).
- 분할은 그룹별로 층화한 70/15/15이다 (train 140 / val 30 / test 30).

- `render_records`에 `--show-spans P001`을 붙이면 그 환자 문서의 처방 근거를 `[[ ]]`로 감싸서 보여 준다.
- 같은 입력으로 다시 실행하면 출력 파일이 완전히 같다 (시드 고정).

| 파일 | 내용 | 읽어도 되는 코드 |
| --- | --- | --- |
| `data/gold/patients.jsonl` | 정답 JSON (환자·그룹·방문·처방, `previous_rx_id` 포함) | 평가, 경계 라벨 생성, 분할(`patient_id`·`group`만) |
| `data/synthetic/records.jsonl` | 청킹 입력. 문서 본문만 (`document_id`, `patient_id`, `format`, `text`) | 모두 (청킹·임베딩·검색은 이것만) |
| `data/gold/record_spans.jsonl` | 정답 위치: 처방 근거 `spans`, 날짜 `date_spans`, 문장 기록 `sentences` | 평가, 경계 라벨 생성 |
| `data/splits/patient_split.json` | 환자 단위 train/val/test 목록 (그룹 정보 없음) | 모두 |
| `docs/sample_patients.md` | 샘플 5명(일반 P001·P007·P008, 긴 기록 P002·P003)의 처방 표와 문서 원문 | 사람이 읽는 용도 |

## 폴더 구조

```
medilog/
├── configs/        설정 파일 (경로, 시드, 청크 크기, Top-K 등)
├── docs/           데이터 스키마 등 문서
├── data/
│   ├── raw/        AI-Hub 원본 (git에 올리지 않음)
│   ├── interim/    전처리 중간 산물 (git에 올리지 않음)
│   ├── synthetic/  생성한 가상 환자 진료 기록
│   ├── gold/       정답 JSON (평가 전용)
│   ├── splits/     환자 단위 train/val/test 분할
│   └── evaluation/ 평가 질문셋, 평가 결과
├── src/
│   ├── preprocess/ 정규화, 가상 환자/기록 생성, 검증, 질문 생성, 데이터 분할
│   ├── chunking/   Fixed-size / Structure-aware / 규칙 기반(rule_chunker.py, B안) / 학습 기반 청킹
│   ├── models/     경계 분류 모델 학습 (A안)
│   ├── retrieval/  임베딩, 검색, 답변 생성
│   └── evaluation/ 검색/답변 평가, 오류 분석
└── results/        실험 결과
```

## 브랜치 규칙

- `main`에 직접 푸시하지 않는다.
- `feat/작업명` 브랜치에서 작업한다.
- PR을 올리고, 팀원 1명 이상 확인 후 merge한다.

## 역할 분담

| 역할 | 담당 영역 | 담당자 |
| --- | --- | --- |
| 역할1 | 데이터 생성 (가상 환자/진료 기록) | |
| 역할2 | 질문·평가 데이터 생성 | |
| 역할3 | 검색·기본 RAG | |
| 역할4 | R0 기준선 + A안 경계 라벨 생성(record_spans.jsonl의 sentences 사용) + ambiguous 비율 측정 + GPU 확인 | |
