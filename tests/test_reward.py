from env.reward import compute_reward


def test_compute_reward_handles_zero_questions():
    reward = compute_reward(
        was_correct=True,
        tokens_allocated=10,
        total_budget=100,
        num_questions=0,
    )
    assert isinstance(reward, float)
