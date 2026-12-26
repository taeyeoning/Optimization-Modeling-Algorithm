# 전력 생산 계획 · Unit Commitment

시간별 수요를 충족하도록 발전기 가동 여부와 출력을 결정합니다. 기동 비용과 운전 비용을 목적함수에 반영하고 최소 가동·정지 시간, 출력 범위, 시간당 출력 변화량을 제약합니다.

| 노트북 | 살펴볼 지점 |
| --- | --- |
| [초기 모형](baseline.ipynb) | 발전기 운전 제약과 수요 균형을 구성한 뒤 송전선 용량을 다루는 과정을 확인합니다. |
| [수정 모형](revised.ipynb) | 시간대와 송전선별로 제약을 구성하는 순서를 초기 모형과 비교합니다. |
| [콜백 모형](lazy-constraints.ipynb) | Gurobi가 정수해 후보를 찾으면 `line_capacity_cb`에서 선로별 흐름을 계산하고 위반된 한도를 추가합니다. |

## 실행 준비

1. `python -m pip install jupyter pandas numpy openpyxl gurobipy`로 패키지를 설치하고 로컬 Gurobi 라이선스를 설정합니다.
2. 이 폴더에 별도로 보유한 `UC_data.xlsx`를 둡니다. 입력 파일은 공개본에서 제외했습니다.
3. Jupyter에서 각 노트북을 새 커널로 시작해 위에서 아래로 실행합니다.

입력 시트는 `Numbers`, `load`, `generator`, `transmission line`, `Shift factror matrix`입니다. 마지막 시트의 철자는 원본 코드와 같습니다. 발전기와 부하의 노드 인덱스가 행렬의 열 순서와 일치하는지 확인하세요.
