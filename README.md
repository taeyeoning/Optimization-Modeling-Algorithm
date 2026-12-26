# 항만 선석 배정과 재계획

선박의 도착 예정 시각(ETA)이 바뀌면 어느 선박을 언제, 어느 선석으로 옮겨야 할까? 이 프로젝트는 강화학습으로 배정을 조정하고, 수리 최적화 모형으로 비교할 수 있는 코드를 담고 있습니다.

| 폴더 | 역할 | 시작 파일 |
| --- | --- | --- |
| [D3QN v2](d3qn_v2/README.md) | 초기 배정과 ETA 변경에 따른 이벤트 재계획 | `d3qn_v2/run.py` |
| [D3QN v3](d3qn_v3/EXPERIMENT2_README_KO.md) | 보상, 경험 재생, 3단계 반환의 영향을 B·E·F 설정으로 비교 | `d3qn_v3/experiment2.py` |
| [CPLEX](cplex/MODEL.md) | 혼합정수 선형계획(MILP)으로 배정 및 재계획 | [실행 방법](cplex/README.md) |
| [common](common/harbor_common/) | v2와 CPLEX가 공유하는 제약 검사와 비용 계산 | `common/harbor_common/` |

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
