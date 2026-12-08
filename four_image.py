"""영상용 조건 변경 실험: 한 번에 4장만 처리할 수 있다고 가정.

저장해 둔 같은 초기 가중치로 돌아가 처음 32장만 실행하고,
갱신 횟수와 A(32장 한 번 갱신) 대비 첫 번째 층 최대 가중치 차이를 출력합니다.

실행: python four_image.py
"""
from common import (
    TARGET_BATCH, fresh_model, get_initial_state, load_data, max_abs_diff, train,
)

# ===== 영상에서 바꾸는 부분 =====
MICRO_BATCH = 4                            # 한 번에 처리할 수 있는 장수
ACCUM_STEPS = TARGET_BATCH // MICRO_BATCH  # 모아야 할 묶음 수 = 32 / 4 = 8 (각 손실은 1/8로 나눔)
# ================================


def main():
    X_train, _, y_train, _ = load_data()
    init_state = get_initial_state()

    # 기준 A: 같은 초기 가중치에서 처음 32장으로 한 번 갱신
    model_A = fresh_model(init_state)
    steps_A, W_A = train(model_A, X_train, y_train, TARGET_BATCH, 1, epochs=1, stop_after=TARGET_BATCH)

    # 4장씩 ACCUM_STEPS번 기울기 누적
    model_4 = fresh_model(init_state)
    steps_4, W_4 = train(model_4, X_train, y_train, MICRO_BATCH, ACCUM_STEPS, epochs=1, stop_after=TARGET_BATCH)

    print(f"한 번에 {MICRO_BATCH}장, {ACCUM_STEPS}묶음 누적, 각 묶음 손실 ÷ {ACCUM_STEPS}")
    print(f"처음 {TARGET_BATCH}장 처리 후")
    print(f"  A 갱신 횟수     : {steps_A}")
    print(f"  4장 갱신 횟수   : {steps_4}")
    print(f"  A 대비 최대 차이: {max_abs_diff(W_A, W_4):.3e}")


if __name__ == "__main__":
    main()
