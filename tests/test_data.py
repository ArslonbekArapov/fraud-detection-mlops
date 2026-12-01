import pandas as pd
import pytest

from fraud_detection.data import DataValidationError, load_dataset, time_split, validate


def test_validate_accepts_good_data(synthetic_df):
    out = validate(synthetic_df)
    assert len(out) == len(synthetic_df)


def test_validate_missing_column(synthetic_df):
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate(synthetic_df.drop(columns=["V3"]))


def test_validate_non_numeric(synthetic_df):
    bad = synthetic_df.copy()
    bad["Amount"] = bad["Amount"].astype(object)
    bad.loc[0, "Amount"] = "abc"
    with pytest.raises(DataValidationError, match="non-numeric"):
        validate(bad)


def test_validate_negative_amount(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[0, "Amount"] = -1
    with pytest.raises(DataValidationError, match="non-negative"):
        validate(bad)


def test_validate_bad_labels(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[0, "Class"] = 2
    with pytest.raises(DataValidationError, match="Target"):
        validate(bad)


def test_validate_empty():
    with pytest.raises(DataValidationError):
        validate(pd.DataFrame())


def test_time_split_is_chronological_and_complete(synthetic_df):
    shuffled = synthetic_df.sample(frac=1, random_state=1)
    s = time_split(shuffled)
    assert len(s.train) + len(s.val) + len(s.test) == len(synthetic_df)
    assert s.train["Time"].max() <= s.val["Time"].min()
    assert s.val["Time"].max() <= s.test["Time"].min()


@pytest.mark.parametrize("train_frac,val_frac", [(0.0, 0.2), (0.8, 0.3), (1.2, 0.1)])
def test_time_split_rejects_bad_fractions(synthetic_df, train_frac, val_frac):
    with pytest.raises(ValueError):
        time_split(synthetic_df, train_frac, val_frac)


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_dataset(tmp_path / "nope.csv")
