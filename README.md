# Optimization Modeling & Algorithm

수리 최적화와 강화학습으로 운영 계획 문제를 푸는 연구와 실습을 정리합니다.

## 수리 최적화 노트북

| 주제 | 핵심 질문 |
| --- | --- |
| [전력 생산 계획](unit-commitment/) | 시간별 수요와 송전 한도를 만족하려면 어떤 발전기를 언제 가동해야 할까? |
| [외판원 문제](traveling-salesman/) | 도시별 연결 조건만으로 생기는 작은 순환 경로를 어떻게 제거할까? |

두 주제 모두 Gurobi 콜백을 활용합니다. 각 폴더에 입력 자료와 실행 환경을 정리했습니다.

## 항만 선석 배정과 재계획

선박 도착이 늦어지면 다음 선박의 접안 일정도 영향을 받습니다. 이 프로젝트는 도착 예정 시각(ETA)이 바뀌었을 때 선박별 접안 위치와 시간을 다시 정하는 문제를 다룹니다. 대기 시간과 출항 지연을 줄이면서 기존 계획을 얼마나 변경해야 하는지 함께 평가합니다.

[연구 코드](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning) · [연구실 홈페이지](https://pnu-opt-lab.github.io/)

| 구성 | 연구 내용 |
| --- | --- |
| [D3QN v2](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/d3qn_v2) | 선박의 초기 배정을 정하고 도착 시각 변경이나 신규 선박에 대응해 일정을 조정합니다. |
| [D3QN v3](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/d3qn_v3) | 보상 방식, 경험 재생 방식, 여러 단계의 보상 합산이 학습에 미치는 영향을 비교합니다. |
| [CPLEX](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/cplex) | 선석 배정 문제를 혼합정수 선형계획(MILP)으로 모델링해 강화학습과 비교합니다. |
| [공통 모듈](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/common) | D3QN v2와 CPLEX의 배정 결과에 같은 제약 검사와 비용 계산 기준을 적용합니다. |

## 합성 데이터로 v3 실행하기

저장소 루트에서 시작합니다. 아래 명령은 짧은 동작 확인용이며 모델 성능을 판단하기에는 학습량이 적습니다.

```powershell
cd d3qn_v3
python -m pip install -r requirements.txt
python generate_dummy.py
python experiment2.py --models B E F --seeds 42 --episodes 5 --batch-size 2 --eval-every 5 --val-events 1 --final-events 1 --final-repeats 1 --out results_smoke
```

B는 기본 보상, E는 종료 보상과 최근 경험을 활용하는 버퍼, F는 E에 3단계 반환을 추가합니다. 같은 평가 조건에서 `total_cost`와 `reference_reward`를 비교하세요.

## v2와 CPLEX 사용하기

저장소 루트에서 필요한 구성 요소의 의존성을 설치합니다. 두 폴더와 common의 상대 위치를 유지하세요.

```powershell
python -m pip install -r d3qn_v2/requirements.txt
python d3qn_v2/run.py --help
python -m pip install -r cplex/requirements.txt
python cplex/run.py --help
```

v2의 [ETA 시나리오 생성 기준](d3qn_v2/MODEL_AND_DATA.md)과 [생성 코드](d3qn_v2/event_replan/generate_eta.py)를 참고하세요. v3의 합성 CSV는 별도 형식입니다. CPLEX는 라이선스에 따라 풀 수 있는 모형의 크기가 제한됩니다.

공개본에는 소스, 테스트, 실행 문서만 포함합니다. 문서에 등장하는 기존 데이터, 학습 가중치와 실험 결과는 별도로 준비해야 합니다.
