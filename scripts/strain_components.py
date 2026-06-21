from __future__ import annotations

import numpy as np
import pandas as pd


STRAIN_EPSILON = 1e-6


def raw_strain_components(
    accepted_rate: pd.Series,
    avg_answers: pd.Series,
    closed_rate: pd.Series,
) -> pd.DataFrame:
    accepted = pd.to_numeric(accepted_rate, errors="coerce").clip(lower=0, upper=1)
    answers = pd.to_numeric(avg_answers, errors="coerce").clip(lower=0)
    closed = pd.to_numeric(closed_rate, errors="coerce").clip(lower=0, upper=1)

    acceptance_pressure = -np.log(accepted + STRAIN_EPSILON)
    answer_activity = np.log1p(answers)
    closure_pressure = -np.log(1 - closed + STRAIN_EPSILON)

    return pd.DataFrame(
        {
            "acceptance_pressure_raw": acceptance_pressure,
            "answer_activity_raw": answer_activity,
            "closure_pressure_raw": closure_pressure,
            "interaction_discussion_unresolved_raw": (
                answer_activity * acceptance_pressure
            ),
        },
        index=accepted_rate.index,
    )


def equal_weight_strain(
    z_acceptance_pressure: pd.Series,
    z_answer_activity: pd.Series,
    z_closure_pressure: pd.Series,
    z_interaction_discussion_unresolved: pd.Series,
) -> pd.Series:
    return (
        z_acceptance_pressure
        - z_answer_activity
        + z_closure_pressure
        + z_interaction_discussion_unresolved
    ) / 4
