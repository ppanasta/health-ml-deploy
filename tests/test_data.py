import numpy as np
import pytest

from ml_service import data


def test_dataset_shape_and_target():
    df = data.load_dataset()
    assert len(df) == 569
    assert len(data.feature_names(df)) == 30
    assert set(df[data.TARGET].unique()) == {0, 1}
    assert df[data.TARGET].sum() == 212  # malignant cases


def test_validate_passes_on_clean_data():
    data.validate(data.load_dataset())


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda d: d.assign(mean_radius=np.nan), "null"),
        (lambda d: d.assign(mean_radius=-1.0), "negative"),
        (lambda d: d.drop(columns=[data.TARGET]), "target"),
        (lambda d: d.head(10), "too few"),
    ],
)
def test_validate_rejects_bad_data(corrupt, message):
    with pytest.raises(data.DataValidationError, match=message):
        data.validate(corrupt(data.load_dataset()))


def test_split_is_stratified_and_disjoint():
    df = data.load_dataset()
    train, val, test = data.split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert not set(train.index) & set(test.index)
    for part in (train, val, test):
        assert abs(part[data.TARGET].mean() - df[data.TARGET].mean()) < 0.03


def test_fingerprint_is_stable_and_sensitive():
    df = data.load_dataset()
    assert data.dataset_fingerprint(df) == data.dataset_fingerprint(df.copy())
    changed = df.copy()
    changed.iloc[0, 0] += 0.001
    assert data.dataset_fingerprint(df) != data.dataset_fingerprint(changed)
