# 외판원 문제 · Traveling Salesman Problem

미국 주도를 한 번씩 방문하고 출발점으로 돌아오는 경로를 찾습니다. 각 도시의 연결 수를 두 개로 제한해도 서로 떨어진 여러 순환 경로가 생길 수 있습니다. [실습 노트북](tsp.ipynb)의 `subtourelim`은 정수해 후보에서 짧은 순환 경로를 찾아 이를 배제하는 제약을 추가합니다.

## 실행 준비

- `python -m pip install jupyter gurobipy folium`으로 패키지를 설치하고 Gurobi 라이선스를 설정합니다.
- [Gurobi 예제의 좌표 데이터](https://github.com/Gurobi/modeling-examples/tree/master/traveling_salesman)를 사용합니다. 같은 디렉터리에 `capitals.json`이 없으면 첫 셀이 GitHub에서 데이터를 읽습니다.
- 새 커널에서 셀을 순서대로 실행합니다. 앞부분은 도시 간 연결을 결정하고 Folium으로 경로를 표시합니다.

뒤쪽의 방문 순서 모형과 5개 도시 연습은 마지막 도시에서 출발점으로 돌아가는 비용을 포함하지 않습니다. 따라서 앞부분의 순환 경로와 목적함수 값을 직접 비교하면 안 됩니다.
