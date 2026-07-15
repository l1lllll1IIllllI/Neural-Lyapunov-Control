# Neural Lyapunov Control: Ubuntu learner–falsifier pipeline

이 디렉터리는 비선형 inverted pendulum에 대해 MATLAB learner와 dReal4 formal
falsifier를 반복하는 재현 가능한 실험 프로젝트다. 기존 32–32 프로토타입은 보존하며,
이 문서의 파이프라인은 별도의 2–6–1 tanh certificate를 사용한다. 현재 인증 영역
`[-2,2]^2`은 이 MATLAB 구현의 범위이며 논문 전체 실험 범위의 정확한 재현이라고
주장하지 않는다.

## 시스템과 부호 규약

상태는 `x=[theta; theta_dot]`이고 다음 동역학을 사용한다.

```text
theta_dot = x2
theta_ddot = (m*g*L*sin(theta) - b*x2 + u)/(m*L^2)
g=9.81, m=0.15, L=0.5, b=0.1
```

MATLAB `lqr`는 `u=-Klqr*x` 규약이므로 프로젝트에 저장되는 제어기는
`K0=-Klqr`, `u=K*x`이다. 기본 `Q=diag([10 1])`, `R=1`이다.

## Neural Lyapunov certificate와 learner

네트워크는 `2 -> fullyConnected(6) -> tanh -> fullyConnected(1) -> tanh`이다.
raw 출력 자체가 아니라 다음 origin-normalized 함수를 인증한다.

```text
V_cert(x) = V_raw(x) - V_raw(0)
V_cert(x) >= cV*||x||^2
Vdot(x) <= -cD*||x||^2
```

따라서 `V_cert(0)=0`은 정의상 정확히 성립하고 gradient는 raw network와 같다.
기본 `cV=cD=1e-3`이다. learner loss는 두 margin violation의 ReLU 평균이다.
formal 마지막 단계에서는 기본적으로 K를 고정한다. `config.updateController=true`로
바꿀 때만 작은 학습률로 K를 함께 갱신한다.

과거 단계 파일이 있다면 Step 08, Step 06 순서로 호환되는 `netV`를 탐색한다.
파일이 없거나 2–6–1 구조가 아니면 seed 0으로 새 후보를 만든다. Step 09 MAT 파일이
있으면 포함된 2×N/N×2 수치 배열을 continuous-optimization counterexample 후보로
추가한다. grid와 fmincon 결과는 수치 진단이며 formal proof가 아니다.

## dReal formal falsifier

영역은 `|theta|<=stateBound`, `|theta_dot|<=stateBound`이며 원점 주변
`theta^2+theta_dot^2 < epsilon`은 제외한다. 기본값은 `stateBound=2`,
`epsilon=0.05^2`, `delta=1e-4`이다. dReal 반례 식은 strict inequality다.

```text
positive: domain AND V_cert < cV*||x||^2
decrease: domain AND Vdot > -cD*||x||^2
```

경계 equality는 원하는 비엄격 certificate 조건을 만족하므로 반례에 포함하지 않는다.
`UNSAT`은 해당 반례 식이 없다는 결과다. `DELTA_SAT`은 실제 반례 또는 delta-relaxed
반례일 수 있으므로 실제 반례라고 단정하지 않는다. 반환 box의 midpoint와 양 끝점을
MATLAB 직접식으로 다시 계산하고, box 주변은 다음 learner iteration의 후보로 쓴다.
인증 대상은 MAT 파일에서 추출하여 생성된 Python 식에 삽입한 구체적인 double weight와
bias이다. 두 질의 모두 UNSAT일 때만 `certified=true`이다.

각 질의와 raw 결과는 다음처럼 보존된다.

```text
results/dreal/formal_01_positive.py
results/dreal/formal_01_positive.txt
results/dreal/formal_01_decrease.py
results/dreal/formal_01_decrease.txt
```

## Ubuntu 22.04/20.04 설치

dReal 공식 설치 스크립트는 Ubuntu 22.04와 20.04에만 자동 적용한다.

```bash
chmod +x scripts/install_dreal_ubuntu.sh
./scripts/install_dreal_ubuntu.sh
```

스크립트는 apt prerequisite, `/opt/dreal`, `.venv-dreal`, PyPI binding을 준비하고 SAT와
UNSAT smoke test를 실행한다. `sudo` 권한이 필요하다. Ubuntu 24.04 등에서는 잘못된
22.04 스크립트를 실행하지 않고 중단한다. 이때 Ubuntu 22.04 host/container 또는 공식
`dreal/dreal4` Docker image를 사용해야 한다. MATLAB backend는 네이티브 Python
binding을 사용하므로 Docker를 선택하면 별도 container backend가 필요하다.

문제 발생 시 `results/dreal/install_dreal.log`와 다음 항목을 확인한다.

- `python3 --version`과 PyPI wheel 지원 버전
- `/opt/dreal/*/bin/dreal` 및 prerequisite 설치
- `import dreal`의 shared-library 오류
- 필요 시 `/opt/dreal/<version>/lib`를 포함하는 `LD_LIBRARY_PATH`
- IBEX와 CLP 설치 상태

## 실행

전체 기본 설정:

```bash
matlab -batch "run_final_pipeline_ubuntu"
```

짧은 dry run은 formal 1회, retraining 5회, 101×101 grid를 사용한다.

```bash
NLC_DRY_RUN=1 matlab -batch "run_final_pipeline_ubuntu"
```

개별 검사:

```bash
.venv-dreal/bin/python scripts/check_dreal.py
matlab -batch "verify_neural_network_equivalence"
```

직접식 검사는 임의 상태 100개 이상에서 dlnetwork의 `V_raw`, normalized `V_cert`,
`dlgradient`, `Vdot`와 analytic 식을 비교한다. 허용오차를 넘으면 dReal export 전에
중단한다.

## 결과와 의미

파이프라인은 401×401 dense grid의 최솟값/최댓값, 두 worst margin score와 위치,
위반 비율을 저장한다. 여섯 초기조건의 `theta`, `theta_dot`, `u`, `V_cert`, `Vdot`,
phase trajectory, final norm과 수렴 판정도 저장한다. trajectory 수렴은 formal 인증이
아니다.

- `trained candidate`: learner가 최적화한 후보
- `numerically checked candidate`: finite dense grid를 통과한 후보
- `continuous-optimization checked candidate`: fmincon 탐색을 통과한 후보
- `dReal-certified candidate`: 지정 영역/epsilon/delta의 두 반례 식이 모두 UNSAT인 후보

성공 시 `step10_dreal_certified_neural_lyapunov.mat`, 그렇지 않으면
`step10_dreal_unverified_candidate.mat`가 생성된다. MAT에는 network, K, 물리 파라미터,
config, certificate 정의, `V_raw(0)`, formal history/status, delta/epsilon/bound,
counterexample buffer, dense-grid/trajectory report와 certified flag가 포함된다.
plot은 `results/final_*.png`, trajectory plot은 `results/plots/`, checkpoint는
`results/checkpoints/`에 저장된다. 모든 난수는 기본 seed 0으로 재현된다.

formal guarantee는 오직 저장된 구체적 weight/K, 지정된 연속 상태 영역과 원점 제외
조건, 주어진 모델 파라미터 및 margin에 한정된다. actuator saturation, 모델 오차,
영역 밖 상태나 floating-point 구현 전체에 대한 보장은 아니다. 더 큰 영역은
`config.stateBound`를 바꾸고 전체 formal pipeline을 다시 실행해야 한다.

## 논문 차선/경로 추종 재현

NeurIPS 2019 Appendix의 단위원 kinematic-bicycle 예제는 다음으로 감사한다.

```bash
matlab -batch "run_path_following_paper"
```

기본 `paper_dynamics`는 Appendix 식 (4)의 속도 계수를 그대로 사용한다. 별도의
`legacy_official_code` 결과는 저자 공개 notebook에서 곡률 항의 속도 계수가 빠진
구현까지 재현한다. 공개된 4자리 반올림 weight/controller를 사용하므로, 새로 얻은
dReal 결과가 논문의 원래 full-precision 후보에 대한 인증을 소급하여 의미하지 않는다.
또한 감사 결과는 query 두 개의 UNSAT 여부와 Lyapunov 안정성 인증을 구분한다. 후자는
원점 평형 `f(0)=0`과 `V(0)=0`까지 만족해야만 true가 될 수 있다.
