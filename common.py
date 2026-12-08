"""공통 설정: 데이터, 모델, 초기 가중치, 학습 루프, 평가.

A·B·C 실험(main_abc.py)과 4장 실험(four_image.py)이 모두 이 파일을 사용하므로
데이터 순서·초기 가중치·학습 설정이 항상 같습니다.
"""
import os

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ---------------- 공통 하이퍼파라미터 ----------------
LR = 0.1            # SGD 학습률
MOMENTUM = 0.0      # 모멘텀 0
EPOCHS = 5          # 5 에포크
TARGET_BATCH = 32   # 재현하려는 기준 배치 크기 (A)
SEED = 42

HERE = os.path.dirname(os.path.abspath(__file__))
INIT_PATH = os.path.join(HERE, "init_weights.pt")

torch.set_num_threads(1)  # CPU 연산 순서를 고정해 결과 재현성을 높임


def load_data():
    """load_digits → 픽셀/16 → 64차원 벡터 → 1280/517 분할.

    분할 뒤 학습 샘플 순서는 그대로 고정(셔플 없음)해서
    A의 첫 32장과 B·C의 첫 네 묶음(8장×4)이 같은 샘플이 되도록 합니다.
    """
    digits = load_digits()
    X = digits.images.reshape(len(digits.images), -1) / 16.0   # (1797, 64)
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=42
    )
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)
    return X_train, X_test, y_train, y_test


def build_model():
    """Linear(64, 32) → ReLU → Linear(32, 10). 출력 10개 점수를 그대로 교차 엔트로피에 넣음."""
    return nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )


def get_initial_state():
    """모델 하나의 초기 가중치를 파일로 저장해 두고, 이후에는 항상 그 파일을 불러옵니다."""
    if not os.path.exists(INIT_PATH):
        torch.manual_seed(SEED)
        torch.save(build_model().state_dict(), INIT_PATH)
    return torch.load(INIT_PATH)


def fresh_model(init_state):
    """저장된 초기 가중치에서 새로 시작하는 모델."""
    model = build_model()
    model.load_state_dict(init_state)
    return model


def train(model, X, y, micro_batch, accum_steps, epochs=EPOCHS, stop_after=None):
    """한 번에 micro_batch장씩 읽고, accum_steps 묶음마다 한 번 가중치를 갱신합니다.

    A  : micro_batch=32, accum_steps=1  → 32장 평균 손실로 한 번 갱신
    B  : micro_batch=8,  accum_steps=1  → 8장 평균 손실로 매번 갱신
    C  : micro_batch=8,  accum_steps=4  → 8장씩 4번 기울기를 모은 뒤 한 번 갱신
    4장: micro_batch=4,  accum_steps=8  → 4장씩 8번 기울기를 모은 뒤 한 번 갱신

    반환값
      steps    : optimizer.step() 실행 횟수
      W_first32: 첫 32장을 다 처리한 순간의 첫 번째 선형 층 가중치(복사본)
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()  # 기본값 reduction="mean": 묶음 안의 평균 손실

    model.train()
    optimizer.zero_grad()            # 시작 전에 기울기를 비움
    steps = 0
    seen = 0
    W_first32 = None
    n = len(X)

    for epoch in range(epochs):
        for i, start in enumerate(range(0, n, micro_batch)):
            xb = X[start:start + micro_batch]
            yb = y[start:start + micro_batch]

            # 1) 순전파 → 묶음의 평균 손실
            loss = loss_fn(model(xb), yb)

            # 2) 손실 나누기: 각 묶음이 32장 전체 평균 손실과 같은 비중(1/accum_steps)을 갖게 함
            loss = loss / accum_steps

            # 3) backward(): 기울기를 계산해 .grad에 "더함"(누적)
            loss.backward()

            # 4) accum_steps 묶음이 모였을 때만 갱신하고, 그 직후 기울기를 지움
            if (i + 1) % accum_steps == 0:
                optimizer.step()        # 모은 기울기로 가중치 갱신
                steps += 1
                optimizer.zero_grad()   # 다음 누적을 위해 기울기 초기화

            seen += len(xb)
            if W_first32 is None and seen == TARGET_BATCH:
                W_first32 = model[0].weight.detach().clone()

            if stop_after is not None and seen >= stop_after:
                return steps, W_first32

    return steps, W_first32


@torch.no_grad()
def evaluate(model, X, y):
    """같은 테스트 517장, 같은 규칙(가장 큰 점수의 클래스 = 예측)으로 평가."""
    model.eval()
    pred = model(X).argmax(dim=1)
    correct = (pred == y).sum().item()
    return correct, correct / len(y)


def max_abs_diff(W_ref, W):
    return (W_ref - W).abs().max().item()
