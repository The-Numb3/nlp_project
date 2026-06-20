# Conversation-Grounded Knowledge Enrichment Planner

## 구현 및 데이터 변경 보고서

- 작성일: 2026-06-20
- 프로젝트: NLP Project1
- 구현 범위: 개인 지식 archive agent의 web-based enrichment planner
- 기준 문서:
  - `docs/goal.md`
  - `project1_README_en.pdf`

---

## 1. 작업 목적

이 프로젝트는 전체 Obsidian 또는 개인 지식 관리 시스템을 구현하는 과제가 아니다. 구현 대상은 사용자의 짧은 대화 맥락을 archive-ready knowledge card로 정리할 때 필요한 외부 정보를 찾도록 web search 계획을 생성하는 Action Planner이다.

시스템의 처리 흐름은 다음과 같다.

```text
Conversation-grounded query
        ↓
Action Planner
        ↓
Search plan
        ↓
Agent Executor + Tavily web search
        ↓
Archive-ready final answer
```

Fine-tuning 대상은 Action Planner뿐이다. `AgentExecutor`와 평가 방식은 과제에서 제공한 스켈레톤을 그대로 사용한다.

---

## 2. 변경 범위

### 2.1 추가된 파일

#### `scripts/generate_datasets.py`

Dataset A와 Dataset B를 결정론적으로 생성하는 스크립트다. 다음 기능을 포함한다.

- QA train 150개 생성
- QA test 30개 생성
- Planning train 150개 생성
- 5개 세부 분야의 균형 검증
- ID 전역 중복 검사
- QA train/test query 누수 검사
- Planning/test query 누수 검사
- Planning query와 QA train query의 1:1 대응 검사
- JSON 필드 및 타입 검사
- plan step 수 검사
- `web_search(...)` 래퍼가 데이터에 직접 저장되지 않았는지 검사
- UTF-8 JSON 출력

생성기는 정적인 주제 카탈로그와 제한된 query template을 사용한다. 따라서 동일한 소스 버전에서 반복 실행하면 같은 JSON이 생성된다.

#### `docs/report/implementation_report.md`

변경 내용, 데이터 생성 방법, 검증 결과, PDF 요구사항 준수 여부와 남은 실행 절차를 기록하는 문서다.

### 2.2 교체된 데이터 파일

- `data/qa_data/train.json`
- `data/qa_data/test.json`
- `data/planning_data/train.json`

기존 파일은 과제 스켈레톤 확인용 샘플 2개씩만 포함하고 있었다. 또한 QA train, QA test, Planning train에 동일 query가 포함되어 test leakage가 발생했다. 세 파일을 실제 프로젝트용 데이터로 전부 교체했다.

### 2.3 수정하지 않은 파일

다음 스켈레톤 파일은 수정하지 않았다.

- `planner.py`
- `agent_executor.py`
- `eval.py`
- `utils/validate_data.py`
- `train.py`
- `README.md`
- `requirements.txt`
- `docs/goal.md`

PDF에서 `planner.py`, `agent_executor.py`, `eval.py`, `utils/validate_data.py`는 수정 불가 파일로 지정되어 있다. `train.py`는 수정 가능하지만 현재 데이터 생성 단계에서는 변경할 필요가 없어 원본을 유지했다.

---

## 3. 데이터셋 설계

## 3.1 상위 task domain

과제의 단일 상위 도메인은 다음과 같이 정의한다.

> Technical Conversation-Grounded Knowledge Enrichment

사용자의 기술 대화를 저장 가능한 지식 카드로 전환하기 위해 필요한 외부 근거를 찾는 task이다. 데이터 다양성을 확보하기 위해 이 상위 도메인 안에서 다음 5개 세부 분야를 사용했다.

1. Database theory
2. LLM, agent, and harness engineering
3. Obsidian and knowledge management
4. Chrome extension and web automation
5. OpenAI API, RAG, and vector search

이 분류는 서로 다른 5개 프로젝트 도메인을 독립적으로 구성한 것이 아니라, 하나의 technical knowledge enrichment task가 다루는 세부 topic strata다.

## 3.2 Dataset A: QA train

파일: `data/qa_data/train.json`

- 총 150개
- 세부 분야별 30개
- 50개 핵심 기술 주제
- 핵심 주제별 3개 conversation-grounded query 변형
- ID 형식: `qa_train_NNN`

각 레코드의 형식은 다음과 같다.

```json
{
  "id": "qa_train_001",
  "query": "Conversation log: ... Build an archive-ready knowledge card ...",
  "answer": "Reference answer"
}
```

모든 query는 단순 검색 질문이 아니라 다음 두 구성요소를 갖는다.

1. 사용자가 무엇을 질문하거나 혼동했는지 설명하는 conversation snippet
2. 대화를 archive-ready knowledge card로 정리하라는 명시적 요청

Reference answer는 해당 카드가 반드시 포함해야 하는 핵심 기술 명제를 한 문장으로 정리했다.

## 3.3 Dataset A: QA test

파일: `data/qa_data/test.json`

- 총 30개
- 세부 분야별 6개
- ID 형식: `qa_test_NNN`
- QA train과 완전히 동일한 query 없음
- Planning train에 포함된 query 없음

Test query는 단일 사실 검색보다 여러 개념을 연결하도록 설계했다. 각 문항은 일반적으로 다음 중 하나 이상을 요구한다.

- 개념 간 관계 설명
- 두 접근 방식의 trade-off 비교
- 실패 원인과 수정 방법 연결
- 아키텍처 구성요소와 운영 위험 연결
- 3개 이상의 기술 개념 종합

예를 들어 단순히 BCNF의 정의만 묻는 대신 functional dependency, redundancy, BCNF condition, lossless decomposition을 함께 설명하도록 요청한다.

PDF는 baseline Task Success Rate가 40% 이하여야 한다고 요구한다. 현재 test set은 이 조건을 고려해 다중 개념 연결형으로 만들었지만, 실제 성공률은 Elice Cloud에서 base evaluation을 실행한 뒤 확정해야 한다.

## 3.4 Dataset B: Planning train

파일: `data/planning_data/train.json`

- 총 150개
- QA train과 query 기준 1:1 대응
- QA test query 포함 0개
- ID 형식: `plan_NNN`
- 모든 plan은 검색 문자열 3개로 구성

레코드 형식은 다음과 같다.

```json
{
  "id": "plan_001",
  "query": "Dataset A train과 동일한 query",
  "plan": [
    "first web search query",
    "second web search query",
    "third web search query"
  ]
}
```

Plan에는 `web_search("...")` 형식을 직접 저장하지 않는다. 제공된 시스템에서 다음 변환이 자동으로 일어나기 때문이다.

1. `train.py`가 plan 항목에 `Step N:`을 붙여 학습 completion을 구성한다.
2. `planner.py`가 `Step N:` 형식의 출력을 파싱한다.
3. `agent_executor.py`가 파싱된 step 문자열을 Tavily 검색어로 전달한다.

따라서 Dataset B에는 검색 도구가 그대로 실행할 수 있는 raw search text만 저장하는 것이 기존 인터페이스와 일치한다.

---

## 4. 데이터 생성 방법론

PDF에 제시된 방법 중 human annotation과 seed + augmentation을 결합했다.

### 4.1 Human-authored topic catalogue

각 세부 분야에서 10개 핵심 주제를 선정해 총 50개 train topic을 작성했다. 각 topic에는 다음 정보를 수동으로 정의했다.

- topic title
- conversation context
- knowledge card가 설명해야 할 focus
- reference answer
- web search query 3개

QA test는 train template에서 자동 추출하지 않고, 여러 개념을 종합하도록 30개를 별도로 작성했다.

### 4.2 Controlled augmentation

각 train topic에 3개의 conversation template을 적용했다. 모든 변형은 같은 기술 개념을 다루지만, 다음과 같이 대화 표현과 archive 요청의 문맥을 달리한다.

- `Conversation log`
- `Conversation excerpt`
- `Notes from a technical conversation`

그 결과 50개 핵심 topic에서 150개의 고유 train query가 만들어진다. 같은 topic의 변형은 동일한 핵심 reference와 search plan을 사용함으로써 모델이 표면적인 문구보다 conversation intent에 대응하는 검색 계획을 학습하도록 했다.

### 4.3 Deterministic generation

외부 API나 임의 난수를 사용하지 않는다. 다음 명령을 실행하면 현재 데이터셋을 동일하게 재생성할 수 있다.

```bash
python scripts/generate_datasets.py
```

---

## 5. 데이터 검증

## 5.1 공식 validator

실행 명령:

```bash
python utils/validate_data.py \
  --qa_train data/qa_data/train.json \
  --qa_test data/qa_data/test.json \
  --plan data/planning_data/train.json
```

실행 결과:

```text
QA train samples    : 150
QA test samples     : 30
Planning samples    : 150
Total failed        : 0
Total warnings      : 0
```

공식 validator를 실패 및 경고 없이 통과했다.

## 5.2 추가 검증

공식 validator가 직접 확인하지 않는 조건도 생성 스크립트와 독립 점검으로 확인했다.

| 검증 항목 | 결과 |
|---|---:|
| QA train 개수 | 150 |
| QA test 개수 | 30 |
| Planning train 개수 | 150 |
| QA train/test query 교집합 | 0 |
| Planning/test query 교집합 | 0 |
| Planning query와 QA train query 집합 일치 | True |
| 전역 ID 중복 | 0 |
| Planning step 수 | 모든 레코드 3개 |
| `web_search(...)` 래퍼 포함 | 0 |
| Conversation/archive 요청 형식 | 180/180 |

## 5.3 재현성 검증

데이터 생성 전후 SHA-256 해시를 비교했다. 생성기를 재실행한 뒤에도 세 JSON 파일의 해시가 동일했다.

```text
data/qa_data/train.json
3724192734BA847AF0E544AE0779F9CAFE0EC01F9C5E3AFCB9B0C28693180BAE

data/qa_data/test.json
FCC5603C6155B4FEBDBB667F08C930F62F0E1E0A17796EB932C1446E0908C08F

data/planning_data/train.json
384DB1FDDCC975FA65473E575D372FC5DF6C595C3F7C20B13CCAA1835C2F3295
```

`scripts/generate_datasets.py`는 Python 구문 검사도 통과했다.

---

## 6. PDF 요구사항 대조

| PDF 요구사항 | 구현 상태 | 근거 |
|---|---|---|
| Dataset A train 120개 이상 | 충족 | 150개 |
| Dataset A test 30개 이상 | 충족 | 30개 |
| Dataset A 스키마: id, query, answer | 충족 | 모든 레코드 동일 스키마 |
| Dataset B 스키마: id, query, plan | 충족 | 모든 레코드 동일 스키마 |
| Dataset B는 QA train query만 사용 | 충족 | query 집합 1:1 일치 |
| Dataset B에 QA test query 사용 금지 | 충족 | 교집합 0 |
| `validate_data.py` 통과 | 충족 | 실패 0, 경고 0 |
| 다중 검색이 필요한 query 권장 | 충족하도록 설계 | 모든 planning sample에 검색 3개 |
| 수정 금지 스켈레톤 보존 | 충족 | planner, executor, eval, validator 미수정 |
| Base success rate 40% 이하 | 측정 대기 | Elice Cloud base eval 필요 |
| Fine-tuning 실행 | 실행 대기 | Elice Cloud GPU 필요 |
| Fine-tuned evaluation | 실행 대기 | 학습 adapter 필요 |
| 결과 비교 및 최종 PDF report | 실행 후 작성 필요 | 현재 문서는 구현 중간 보고서 |

현재 코드와 데이터에서 확인된 PDF 직접 위반 사항은 없다. 다만 base success rate 조건은 정적 데이터 검사로 증명할 수 없으며 실제 평가 결과가 필요하다.

---

## 7. Elice Cloud 실행 절차

## 7.1 환경 준비

README에 지정된 Python 및 CUDA 환경을 만든 뒤 dependency를 설치한다.

```bash
conda create -n project1 python=3.10 -y
conda activate project1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

API key는 코드나 JSON에 저장하지 않는다.

```bash
export TAVILY_API_KEY="..."
wandb login
```

W&B를 사용하지 않는 경우 학습 명령에서 `--wandb_project`를 생략한다.

## 7.2 데이터 검증

```bash
python utils/validate_data.py \
  --qa_train data/qa_data/train.json \
  --qa_test data/qa_data/test.json \
  --plan data/planning_data/train.json
```

## 7.3 Base evaluation

```bash
python eval.py \
  --qa_test data/qa_data/test.json \
  --tavily_key "$TAVILY_API_KEY" \
  --output results/eval_base.json
```

확인할 조건:

- 결과 파일 정상 생성
- sample 수 30개
- Task Success Rate 40% 이하
- 실패가 검색 계획 실패인지, 검색 결과 실패인지, answer synthesis 표현 차이인지 구분

Base success rate가 40%를 초과하면 reference answer를 부정확하게 바꾸지 않는다. 단일 검색만으로 해결되는 test query가 있는지 검토하고, 필요한 경우 여러 근거를 연결하는 새로운 test query로 교체한 뒤 모든 누수 검사를 다시 수행한다.

## 7.4 Planner fine-tuning

```bash
python train.py \
  --data data/planning_data/train.json \
  --output checkpoints/planner \
  --epochs 3 \
  --wandb_project agent-training
```

학습 후 확인할 항목:

- `checkpoints/planner` adapter 생성
- train loss 추이
- 비정상 종료 또는 CUDA OOM 여부
- W&B logging 사용 시 run과 plot 정상 기록

## 7.5 Fine-tuned evaluation

```bash
python eval.py \
  --qa_test data/qa_data/test.json \
  --adapter checkpoints/planner \
  --tavily_key "$TAVILY_API_KEY" \
  --output results/eval_finetuned.json
```

평가 후 다음 값을 최종 보고서에 기록한다.

- Base Task Success Rate
- Fine-tuned Task Success Rate
- 절대 개선 폭
- 성공으로 바뀐 sample 수
- 여전히 실패한 sample 수
- base와 fine-tuned search plan 비교 사례

---

## 8. 평가 시 주의할 위험

## 8.1 Reference answer의 exact substring 판정

`eval.py`는 의미 유사도를 평가하지 않는다. punctuation과 대소문자를 정규화한 뒤 reference answer 전체가 final answer에 부분 문자열로 포함되는지 확인한다.

현재 reference answer는 다음 범위의 한 문장이다.

- Train: 9~18단어
- Test: 10~18단어

따라서 final answer가 의미상 정확해도 다른 표현을 사용하면 실패할 수 있다. 이것은 데이터 형식 위반은 아니지만 실제 성공률이 의미적 품질보다 낮게 측정될 위험이다. 최종 분석에서는 의미상 정답인데 exact substring 때문에 실패한 사례를 별도 failure case로 기록해야 한다.

## 8.2 세부 분야의 폭

PDF는 하나의 domain을 선택하도록 설명한다. 현재 데이터의 5개 분야는 독립된 과제 도메인이 아니라 technical conversation knowledge enrichment라는 하나의 상위 task domain 안의 세부 분류로 정의했다. 최종 제출 보고서에서도 같은 설명을 유지해야 한다.

## 8.3 Synthetic augmentation

QA train 150개는 50개 핵심 topic에 3개 query 변형을 적용해 만들었다. PDF는 seed + augmentation을 허용하지만, 최종 보고서에는 이 방법과 데이터 품질에 미친 영향을 명시해야 한다.

## 8.4 실제 성능 미측정

로컬 환경에는 학습에 필요한 NVIDIA GPU, CUDA dependency, Tavily key가 준비되어 있지 않아 base/fine-tuned evaluation을 실행하지 않았다. 성능 수치를 추정하거나 임의로 기록하지 않았으며, 최종 결과는 Elice Cloud 실행 후 추가해야 한다.

---

## 9. 결과 기록 템플릿

Elice Cloud 실행 후 아래 표를 실제 값으로 갱신한다.

| 항목 | Base | Fine-tuned | 차이 |
|---|---:|---:|---:|
| Task Success Rate | 미측정 | 미측정 | 미측정 |
| 성공 sample 수 | 미측정 / 30 | 미측정 / 30 | 미측정 |
| 실패 sample 수 | 미측정 / 30 | 미측정 / 30 | 미측정 |

개선된 planning 예시:

```text
Query:
[Elice 실행 후 대표 query 기록]

Base plan:
[Elice 실행 결과 기록]

Fine-tuned plan:
[Elice 실행 결과 기록]

Analysis:
[검색 단계의 구체성, 개념 분해, 누락된 근거를 비교]
```

대표 실패 사례:

```text
Query:
[실패 query 기록]

Failure category:
- planner failure
- search failure
- synthesis failure
- exact-substring metric mismatch

Analysis:
[실패 원인과 개선 방향 기록]
```

---

## 10. 현재 결론

데이터 생성 및 정적 검증 단계는 완료되었다.

- QA train 150개
- QA test 30개
- Planning train 150개
- 공식 validator 실패 0, 경고 0
- train/test query leakage 0
- planning/test query leakage 0
- 수정 금지 스켈레톤 파일 변경 없음

현재 코드와 데이터에서는 과제 PDF의 직접적인 위반 사항이 확인되지 않았다. 남은 필수 단계는 Elice Cloud에서 base evaluation, Action Planner fine-tuning, fine-tuned evaluation을 실행하고 실제 성능 수치와 비교 사례를 최종 제출용 PDF report에 반영하는 것이다.
