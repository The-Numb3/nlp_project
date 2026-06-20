이번 프로젝트의 목표는 제공된 NLP Project1 스켈레톤을 기반으로, 우리 개인 지식 archive/Obsidian 자동화 프로젝트에 필요한 하나의 모듈을 과제 형식에 맞게 구현하는 것이다.

중요한 제약은 action space가 사실상 `web_search("...")`로 제한되어 있다는 점이다. 따라서 전체 “대화 로그 → insight 추출 → Obsidian/DB 저장 → graph 연결” 시스템을 구현하려고 하면 과제 구조와 맞지 않는다. 이번 과제에서는 그 전체 시스템 중 “대화 로그를 지식 카드로 정리하기 위해 필요한 외부 정보를 검색하는 Planner” 모듈만 구현 대상으로 삼는다.

프로젝트 task 정의는 다음과 같다.

**Task name:** Conversation-Grounded Knowledge Enrichment Planner

**Goal:** 사용자의 짧은 대화 로그 또는 질문 맥락이 주어졌을 때, 그 내용을 지식 archive에 저장 가능한 knowledge card로 정리하기 위해 필요한 외부 근거 정보를 web search로 찾고, 최종적으로 archive-ready answer를 생성하는 QA agent를 만든다.

즉, 입력은 단순 검색 질문이 아니라 conversation snippet 기반 요청이다.

예시 입력:

```text
Conversation log:
User asked whether functional dependencies cause redundancy.
Then the user asked how BCNF decomposition works.

Build an archive-ready knowledge card explaining the relationship between functional dependency, redundancy, and BCNF decomposition.
```

이때 좋은 Action Planner는 다음처럼 검색 계획을 만들어야 한다.

```text
web_search("functional dependency redundancy database normalization")
web_search("BCNF decomposition algorithm lossless join")
web_search("3NF BCNF dependency preservation difference")
```

최종 답변은 단순 QA 답변이 아니라, 지식 archive에 저장 가능한 형태의 structured knowledge card를 목표로 한다.

예시 최종 답변의 방향:

```markdown
# Knowledge Card: Functional Dependency and BCNF Decomposition

## User Context
The user was confused about whether functional dependencies directly cause redundancy.

## Core Concept
Functional dependencies do not directly create redundancy. Redundancy appears when a relation schema stores dependent attributes together in a way that violates desirable normal forms.

## External Knowledge Needed
- Definition of functional dependency
- BCNF condition
- BCNF decomposition algorithm
- Lossless join and dependency preservation

## Archive Note
BCNF decomposition repeatedly decomposes a relation when there exists a non-trivial FD X -> Y where X is not a superkey.
```

이번 작업에서 Codex가 해야 할 일은 다음과 같다.

1. 현재 repo 구조와 스켈레톤 코드를 읽는다.
2. `planner.py`, `agent_executor.py`, `eval.py`, `utils/validate_data.py`의 입력/출력 형식과 수정 가능 여부를 확인한다.
3. 제공 sample JSON을 읽고 Dataset A와 Dataset B의 정확한 schema를 파악한다.
4. 과제 README의 제약을 지키면서 다음 dataset 생성 전략을 명세화한다.

   * Dataset A: `data/qa_data/train.json`, `data/qa_data/test.json`
   * Dataset B: `data/planning_data/train.json`
   * Dataset A train은 120개 이상
   * Dataset A test는 30개 이상
   * Dataset B는 Dataset A의 train query만 사용
   * test query는 planning data에 절대 포함하지 않음
5. task domain은 다음 범위로 제한한다.

   * database theory conversation → archive card
   * LLM/agent/harness engineering conversation → archive card
   * Obsidian/knowledge management conversation → archive card
   * Chrome extension / web automation conversation → archive card
   * OpenAI API / RAG / vector search conversation → archive card
6. 각 sample은 “conversation snippet + archive request” 형태의 query를 갖도록 한다.
7. 각 answer는 archive-ready knowledge card의 핵심 내용을 reference answer로 갖도록 한다.
8. 각 planning sample은 해당 archive card를 만들기 위해 필요한 web search query들을 포함해야 한다.
9. base model의 task success rate가 40%를 넘지 않도록, test query는 단일 검색으로 풀기 어렵고 여러 개념을 연결해야 하는 형태로 만든다.
10. `validate_data.py`를 통과하도록 데이터 형식, id 중복, train/test leakage 여부를 확인한다.
11. 필요하다면 데이터 생성 스크립트를 새로 작성하되, 수정 불가 파일은 수정하지 않는다.
12. `train.py`는 README에서 수정 가능하다고 되어 있으므로, 필요 시 epoch, output path, logging 관련 부분만 안전하게 조정한다.
13. 실행 명령어는 README 흐름을 따른다.

    * validate
    * base eval
    * train
    * fine-tuned eval
14. 결과는 `results/eval_base.json`, `results/eval_finetuned.json`로 저장한다.
15. 마지막으로 report 작성에 필요한 수치를 정리한다.

    * Dataset 생성 방법
    * Task 정의
    * Base success rate
    * Fine-tuned success rate
    * 개선된 planning 예시
    * 실패 사례
    * 이 모듈이 전체 개인 지식 archive system에서 담당하는 역할

중요한 점은 이 과제를 “전체 Obsidian archive agent 구현”으로 설명하지 않는 것이다. 정확한 설명은 다음과 같다.

This project focuses on the web-based enrichment module of a personal knowledge archive agent. Given a conversation snippet, the Action Planner generates web search plans for external knowledge needed to convert the conversation into an archive-ready knowledge card. The full archive system may later store the generated card into Obsidian, a database, or a knowledge graph, but this project only fine-tunes and evaluates the web search planning stage.
