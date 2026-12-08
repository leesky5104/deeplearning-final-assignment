"""A·B·C 실험: 5 에포크 학습 후 결과표를 출력합니다.

실행: python main_abc.py
"""
from common import (
    EPOCHS, evaluate, fresh_model, get_initial_state, load_data, max_abs_diff, train,
)

# 실험 이름: (한 번에 읽는 장수, 몇 묶음마다 갱신할지)
EXPERIMENTS = {
    "A": (32, 1),   # 기준: 32장 평균 손실로 한 번 갱신
    "B": (8, 1),    # 작은 배치: 8장마다 갱신
    "C": (8, 4),    # 기울기 누적: 8장 × 4묶음 후 한 번 갱신
}


def main():
    X_train, X_test, y_train, y_test = load_data()
    init_state = get_initial_state()
    print(f"학습 {len(X_train)}장 / 테스트 {len(X_test)}장, {EPOCHS} 에포크\n")

    results = {}
    for name, (micro_batch, accum_steps) in EXPERIMENTS.items():
        model = fresh_model(init_state)            # 매번 같은 초기 가중치에서 시작
        steps, W32 = train(model, X_train, y_train, micro_batch, accum_steps)
        correct, acc = evaluate(model, X_test, y_test)
        W_final = model[0].weight.detach().clone()
        results[name] = dict(steps=steps, W32=W32, W_final=W_final, correct=correct, acc=acc)

    W_A = results["A"]["W32"]
    print("방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수/517 | 정확도")
    print("-----+----------------------------+--------------+-------------+--------")
    for name, r in results.items():
        diff_str = "0 (자기 자신)" if name == "A" else f"{max_abs_diff(W_A, r['W32']):.3e}"
        print(f"  {name}  | {diff_str:>26} | {r['steps']:>12} | {r['correct']:>7}/{len(y_test)} | {r['acc']:.2%}")

    print("\n[참고] 5 에포크 후 첫 번째 층 가중치의 A 대비 최대 차이")
    for name in ("B", "C"):
        print(f"  A vs {name}: {max_abs_diff(results['A']['W_final'], results[name]['W_final']):.3e}")


if __name__ == "__main__":
    main()
