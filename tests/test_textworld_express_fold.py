import pytest

from tales.textworld_express import twx_env


@pytest.mark.parametrize(
    "split, fold", [("train", "train"), ("valid", "dev"), ("test", "test")]
)
def test_reset_uses_same_fold_as_seed_selection(split, fold, monkeypatch):
    class Backend:
        def getValidSeedsTrain(self):
            return [2, 3]

        def getValidSeedsDev(self):
            return [22, 23]

        def getValidSeedsTest(self):
            return [42, 43]

        def reset(self, **kwargs):
            self.params = kwargs
            return "obs", {"taskDescription": "task", "score": 0, "validActions": []}

        def getGoldActionSequence(self):
            return []

    backend = Backend()
    monkeypatch.setattr(twx_env.twx, "TextWorldExpressEnv", lambda **kwargs: backend)
    env = twx_env.TextWorldExpressEnv("coin", "", split=split)
    env.reset(seed=1)
    assert (backend.params["gameFold"], backend.params["seed"]) == (
        fold,
        {"train": 3, "valid": 23, "test": 43}[split],
    )
