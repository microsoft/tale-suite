import pytest

from agents import random, walkthrough


@pytest.mark.parametrize(
    "module, cls",
    [
        (random, random.RandomAgent),
        (walkthrough, walkthrough.WalkthroughAgent),
    ],
)
def test_observation_only_agent_reports_token_breakdown(monkeypatch, module, cls):
    monkeypatch.setattr(module, "get_token_counter", lambda: lambda *, text: len(text))
    agent = cls()
    obs = "There is a coin on the table."
    info = {"admissible_commands": ["take coin"], "extra.walkthrough": ["take coin"]}
    agent.reset(obs, info, "CoinCollector")
    action, stats = agent.act(obs, 0, False, info)

    assert action == "take coin"
    assert stats["nb_tokens_prompt"] == stats["nb_tokens"] == len(obs)
    assert stats["nb_tokens_response"] == 0
