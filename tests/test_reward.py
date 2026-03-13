from env.reward import compute_reward


def test_compute_reward_handles_zero_questions():
    reward = compute_reward(
        was_correct=True,
        tokens_allocated=10,
        total_budget=100,
        num_questions=0,
    )
    assert isinstance(reward, float)


def test_compute_reward_clamps_negative_allocations():
    reward = compute_reward(
        was_correct=True,
        tokens_allocated=-50,
        total_budget=100,
        num_questions=10,
    )
    # correctness (1.0) + max efficiency bonus (0.1)
    assert reward == 1.1


def test_compute_reward_still_penalizes_overspending():
    reward = compute_reward(
        was_correct=True,
        tokens_allocated=150,
        total_budget=100,
        num_questions=10,
    )
    assert reward < 1.0
