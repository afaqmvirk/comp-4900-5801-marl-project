import numpy as np
import pytest

from lunar.credit_study import CONTRASTS, METRICS, episode_arrays, freeze_json


def test_factorial_contrasts_distinguish_main_effects_from_interaction():
    # Cell values are baseline + credit + shaping + joint interaction.
    values = {"shared": 3, "difference": 7, "shaping": 5, "full": 12, "deletion_shaped": 11}
    effects = {name: sum(w * values[m] for m, w in weights.items())
               for name, weights in CONTRASTS.items()}
    assert effects["difference_main"] == 5.5
    assert effects["shaping_main"] == 3.5
    assert effects["interaction"] == 3
    assert effects["full_minus_shared"] == 9
    assert effects["deletion_shaped_minus_full"] == -1


def test_frozen_plan_and_paired_map_identity(tmp_path):
    path = tmp_path / "locked.json"
    freeze_json(path, {"seed": 3})
    freeze_json(path, {"seed": 3})
    with pytest.raises(ValueError, match="differs"):
        freeze_json(path, {"seed": 4})
    ids = ["first", "second"]
    rows = [dict.fromkeys(METRICS, 0.0) | dict(map=i, map_hash=k, steps=512.)
            for i, k in enumerate(ids)]
    assert np.all(episode_arrays(rows, ids)["steps"] == 512)
    with pytest.raises(ValueError, match="hashes"):
        episode_arrays(rows, ids[::-1])
