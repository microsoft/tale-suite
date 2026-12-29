from types import SimpleNamespace

import pandas as pd
import pytest

import benchmark


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("action, expected", [("take coin", 0), ("drop coin", 1)])
def test_invalid_actions_use_commands_available_at_decision_time(
    replay, action, expected
):
    def info(actions):
        return {
            "admissible_commands": actions,
            "score": 0,
            "max_score": 10,
            "moves": 1,
            "feedback": "next room",
        }

    state = benchmark._make_state("room", info(["take coin"]))
    env = SimpleNamespace(step=lambda _: ("room", 0, False, info(["drop coin"])))
    stats = {
        "prompt": None,
        "response": None,
        "nb_tokens": 0,
        "nb_tokens_prompt": 0,
        "nb_tokens_response": 0,
    }
    agent = SimpleNamespace(history=[], act=lambda *args: (action, stats))
    run = SimpleNamespace(log=lambda *args, **kwargs: None)
    args = SimpleNamespace(nb_steps=1, admissible_commands=True, debug=False)
    if replay:
        df = pd.DataFrame([{"Step": 1, "Action": action, "Observation": "room"}])
        benchmark.replay_trajectory(env, agent, df, state, run, args, "game", 0)
    else:
        benchmark.play_with_agent(env, agent, state, run, args, "game", 0, 1)

    assert state["nb_invalid_actions"] == expected
