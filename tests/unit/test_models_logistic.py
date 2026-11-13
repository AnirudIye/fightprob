from datetime import date

import numpy as np
import polars as pl
import pytest

from fightprob.eval.checkpoints import STAT_COLUMNS
from fightprob.models.logistic import (
    DIFFERENTIALS,
    EvidenceModel,
    design_matrix,
    evidence_matrix,
    fit_logistic,
    predict,
)


def _checkpoints(rows: int, seed: int = 0) -> pl.DataFrame:
    """Synthetic checkpoints where the strike differential and the prior drive the outcome."""
    rng = np.random.default_rng(seed)
    prior = rng.uniform(0.2, 0.8, rows)
    sig_a = rng.integers(0, 60, rows)
    sig_b = rng.integers(0, 60, rows)
    logit = np.log(prior / (1 - prior)) + (sig_a - sig_b) / 10
    a_won = rng.uniform(size=rows) < 1 / (1 + np.exp(-logit))
    data: dict[str, object] = {
        "fight_id": [f"f{i}" for i in range(rows)],
        "event_date": [date(2024, 1, 1)] * rows,
        "after_round": [1 + i % 2 for i in range(rows)],
        "prior": prior,
        "a_won": a_won,
    }
    for name in (*STAT_COLUMNS, "rounds_led"):
        data[f"{name}_a"] = sig_a if name == "sig_landed" else np.zeros(rows, dtype=int)
        data[f"{name}_b"] = sig_b if name == "sig_landed" else np.zeros(rows, dtype=int)
    return pl.DataFrame(data)


def test_design_matrix_has_the_prior_logit_and_scaled_differentials() -> None:
    checkpoints = _checkpoints(4)
    matrix = design_matrix(checkpoints)
    assert matrix.shape == (4, 1 + len(DIFFERENTIALS))
    prior = checkpoints["prior"].to_numpy()
    assert matrix[:, 0] == pytest.approx(np.log(prior / (1 - prior)))
    expected = (checkpoints["sig_landed_a"] - checkpoints["sig_landed_b"]).to_numpy() / 10
    assert matrix[:, 1] == pytest.approx(expected)


def test_fit_recovers_the_weights_that_generated_the_data() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(20_000, 2))
    true_weights = np.array([1.5, -0.7])
    labels = (rng.uniform(size=20_000) < 1 / (1 + np.exp(-features @ true_weights))).astype(float)
    weights = fit_logistic(features, labels, l2=1e-6)
    assert weights == pytest.approx(true_weights, abs=0.08)
    assert predict(np.zeros((1, 2)), weights)[0] == pytest.approx(0.5)  # no intercept


def test_evidence_changes_sign_with_the_fighters_and_late_breaks_share_a_fit() -> None:
    rng = np.random.default_rng(0)
    stats = (
        "kd", "sub_att", "sig_landed", "head_landed", "total_landed", "ctrl_s", "td_landed",
        "last_kd", "last_sig_landed", "last_ctrl_s", "body_landed", "ground_landed",
    )  # fmt: skip
    size = 40
    lead = rng.normal(size=size)
    shared = {
        "after_round": np.arange(size) % 4 + 1,
        "scheduled_rounds": np.full(size, 5),
        "weight_class": ["Women's Heavyweight Bout"] * size,
        "a_won": lead > 0,
    }
    values = {f"{name}_{side}": rng.integers(0, 30, size) * 1.0 for name in stats for side in "ab"}
    prior = rng.uniform(0.1, 0.9, size)
    frame = pl.DataFrame(
        {**values, **shared, "prior": prior, "card_lead": lead, "last_round_lead": lead / 2}
    )
    swapped = {f"{name}_{a}": values[f"{name}_{b}"] for name in stats for a, b in ("ab", "ba")}
    mirror = pl.DataFrame(
        {**swapped, **shared, "prior": 1 - prior, "card_lead": -lead, "last_round_lead": -lead / 2}
    )
    assert np.allclose(evidence_matrix(frame), -evidence_matrix(mirror))
    model = EvidenceModel.fit(frame)
    assert set(model.weights) == {1, 2, 3}
    assert model.predict(frame)["p_model"].is_between(0, 1).all()
