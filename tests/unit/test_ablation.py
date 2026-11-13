import numpy as np
import polars as pl
import pytest

from fightprob.eval.ablation import ablate, stacked


def _scored(count: int, seed: int) -> pl.DataFrame:
    """Checkpoints where one model knows the result's odds and the other is noise."""
    rng = np.random.default_rng(seed)
    truth = rng.uniform(0.1, 0.9, count)
    return pl.DataFrame(
        {
            "fight_id": [f"f{n // 2}" for n in range(count)],
            "a_won": rng.uniform(size=count) < truth,
            "p_good": truth,
            "p_noise": rng.uniform(0.3, 0.7, count),
        }
    )


def test_the_stack_of_all_models_is_the_reference_and_a_useless_model_adds_nothing() -> None:
    validation, holdout = _scored(4000, 0), _scored(4000, 1)
    table = ablate(validation, holdout, {"p_good": "good", "p_noise": "noise"})
    assert table["models"].to_list() == ["good + noise", "good", "noise"]
    full, good, noise = table.rows(named=True)
    assert full["accuracy_vs_stack"] == 0.0 and full["log_loss_vs_stack"] == 0.0
    assert good["log_loss_vs_stack"] == pytest.approx(0.0, abs=0.003)  # noise adds nothing
    assert noise["log_loss_vs_stack"] > 0.05 and noise["log_loss_low"] > 0  # good is missed
    weights, _ = stacked(validation, holdout, ["p_good", "p_noise"])
    assert weights[0] == pytest.approx(1.0, abs=0.1) and abs(weights[1]) < 0.3


def test_sets_can_be_compared_with_a_model_that_is_not_one_of_them() -> None:
    validation, holdout = _scored(4000, 0), _scored(4000, 1)
    holdout = holdout.with_columns(p_shipped=pl.col("p_good"))  # a model with fixed weights
    table = ablate(validation, holdout, {"p_good": "good", "p_noise": "noise"}, against="p_shipped")
    full, good, noise = table.rows(named=True)
    assert good["log_loss_vs_stack"] == pytest.approx(0.0, abs=0.003)
    assert full["log_loss_vs_stack"] != 0.0  # the fitted full set is no longer the reference
    assert noise["log_loss_vs_stack"] > 0.05
