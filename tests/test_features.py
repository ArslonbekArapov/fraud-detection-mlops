import numpy as np
import pandas as pd

from fraud_detection.features import ENGINEERED_FEATURES, FraudFeatures


def test_output_columns(synthetic_df):
    out = FraudFeatures().fit_transform(synthetic_df)
    assert list(out.columns) == ENGINEERED_FEATURES
    assert not out.isna().any().any()


def test_time_is_cyclical(synthetic_df):
    row = synthetic_df.iloc[[0, 0]].copy()
    row["Time"] = [23 * 3600, 24 * 3600 + 23 * 3600]  # 23:00 on day 1 and day 2
    out = FraudFeatures().transform(row)
    np.testing.assert_allclose(out["hour_sin"].iloc[0], out["hour_sin"].iloc[1])
    np.testing.assert_allclose(out["hour_cos"].iloc[0], out["hour_cos"].iloc[1])


def test_log_amount(synthetic_df):
    row = synthetic_df.iloc[[0]].copy()
    row["Amount"] = [99.0]
    out = FraudFeatures().transform(row)
    assert out["log_amount"].iloc[0] == np.log1p(99.0)


def test_does_not_modify_input(synthetic_df):
    before = synthetic_df.copy()
    FraudFeatures().transform(synthetic_df)
    pd.testing.assert_frame_equal(before, synthetic_df)
