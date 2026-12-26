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

[연구 코드와 실행 가이드](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning) · [연구실 홈페이지](https://pnu-opt-lab.github.io/)

| 구성 | 연구 내용 |
| --- | --- |
| [D3QN v2](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/d3qn_v2) | 선박의 초기 배정을 정하고 도착 시각 변경이나 신규 선박에 대응해 일정을 조정합니다. |
| [D3QN v3](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/d3qn_v3) | 보상 방식, 경험 재생 방식, 여러 단계의 보상 합산이 학습에 미치는 영향을 비교합니다. |
| [CPLEX](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/cplex) | 선석 배정 문제를 혼합정수 선형계획(MILP)으로 모델링해 강화학습과 비교합니다. |
| [공통 모듈](https://github.com/taeyeoning/Optimization-Modeling-Algorithm/tree/harbor-planning/common) | D3QN v2와 CPLEX의 배정 결과에 같은 제약 검사와 비용 계산 기준을 적용합니다. |
