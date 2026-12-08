# 숫자 이미지 8장씩으로 32장 배치 학습 재현하기 (기울기 누적)

딥러닝 기말 개인 프로젝트. 손글씨 숫자(`load_digits`) 분류 신경망을 대상으로 다음 세 가지 학습 방법을 비교합니다.

| 실험 | 한 번에 읽는 사진 | 가중치 갱신 시점 |
|---|---|---|
| A · 기준 | 32장 | 32장 평균 손실로 한 번 갱신 |
| B · 작은 배치 | 8장 | 8장 평균 손실로 매번 갱신 |
| C · 기울기 누적 | 8장 | 8장씩 4번 기울기를 모은 뒤(각 손실 ÷ 4) 한 번 갱신 |

## 필요한 패키지

- Python 3.9 이상
- `torch`, `scikit-learn`, `numpy` (CPU만으로 실행됩니다)

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
# 1) A·B·C 실험 (5 에포크): 결과표 출력
python main_abc.py

# 2) 4장 조건 실험 (처음 32장만): 갱신 횟수와 A 대비 최대 가중치 차이 출력
python four_image.py
```

두 스크립트 모두 저장소에 포함된 `init_weights.pt`(같은 초기 가중치)에서 시작합니다.
이 파일이 없으면 `torch.manual_seed(42)`로 새로 만들어 저장합니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `common.py` | 데이터 분할, 모델, 초기 가중치 저장·불러오기, 학습 루프(`train`), 평가 |
| `main_abc.py` | A·B·C 실험과 결과표 출력 |
| `four_image.py` | 한 번에 4장만 처리할 때 8묶음을 누적하는 실험 |
| `init_weights.pt` | 모든 실험이 함께 쓰는 초기 가중치 |

## 공통 설정

- 데이터: `load_digits()`, 픽셀 ÷ 16, 64차원 벡터로 펼침
- 분할: `train_test_split(train_size=1280, stratify=y, random_state=42)` → 학습 1280장 / 테스트 517장
- 학습 데이터 순서 고정(셔플 없음): A의 첫 32장과 B·C의 첫 네 묶음이 같은 샘플
- 모델: `Linear(64, 32) → ReLU → Linear(32, 10)`
- 손실: 평균 교차 엔트로피 / 옵티마이저: `SGD(lr=0.1, momentum=0)` / 5 에포크

## 기울기 누적의 핵심 (`common.py`의 `train`)

```python
loss = loss_fn(model(xb), yb) / accum_steps   # 각 묶음이 32장 평균 손실과 같은 비중을 갖도록
loss.backward()                               # 기울기를 .grad에 더함(누적)
if (i + 1) % accum_steps == 0:
    optimizer.step()                          # 모은 기울기로 한 번 갱신
    optimizer.zero_grad()                     # 다음 누적을 위해 기울기 초기화
```
