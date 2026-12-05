import numpy as np
import pytest

from src.ml.evaluate import DEFAULT_THRESHOLD, compute_metrics, threshold_for_recall


Y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
P = np.array([0.1, 0.2, 0.3, 0.6, 0.9, 0.8, 0.4, 0.2])


def test_metrics_match_hand_calculation():
    m = compute_metrics(Y, P, {"t": 0.5})
    op = m["operating_points"]["t"]
    cm = op["confusion_matrix"]

    # predictions at 0.5: [0,0,0,1,1,1,0,0]
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (4, 1, 1, 2)
    assert cm["matrix"] == [[4, 1], [1, 2]]
    assert op["accuracy"] == pytest.approx(0.75)
    assert op["precision"] == pytest.approx(2 / 3)
    assert op["recall"] == pytest.approx(2 / 3)
    assert op["f1"] == pytest.approx(2 / 3)
    assert op["false_negative_rate"] == pytest.approx(1 / 3)
    assert m["roc_auc"] == pytest.approx(14 / 15)         # 14 of 15 pos/neg pairs ranked correctly
    assert m["pr_auc"] == pytest.approx((1 + 1 + 0.75) / 3)  # precision at each positive's rank
    assert m["base_rate"] == pytest.approx(3 / 8)
    assert op["classification_report"]["breakdown"]["support"] == 3


def test_multiple_operating_points():
    m = compute_metrics(Y, P, {"a": 0.5, "b": 0.35})
    assert m["operating_points"]["b"]["recall"] == pytest.approx(1.0)  # 0.4 now counts
    assert m["operating_points"]["b"]["confusion_matrix"]["fn"] == 0


def test_single_class_gives_none_not_fake_numbers():
    m = compute_metrics(np.zeros(5), np.linspace(0, 1, 5), {"t": 0.5})
    assert m["roc_auc"] is None and m["pr_auc"] is None
    assert m["notes"]
    op = m["operating_points"]["t"]
    assert op["false_negative_rate"] is None
    assert len(op["confusion_matrix"]["matrix"]) == 2  # still a 2x2 matrix


def test_no_predicted_positives_does_not_crash():
    m = compute_metrics(Y, np.zeros(len(Y)), {"t": 0.5})
    assert m["operating_points"]["t"]["precision"] == 0.0
    assert m["operating_points"]["t"]["recall"] == 0.0


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="shape"):
        compute_metrics(Y, P[:-1], {"t": 0.5})
    with pytest.raises(ValueError, match="NaN"):
        compute_metrics(Y, np.where(np.arange(8) == 2, np.nan, P), {"t": 0.5})


def test_threshold_for_recall_picks_best_precision_meeting_target():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    thr, point = threshold_for_recall(y, p, recall_target=1.0)
    assert thr == pytest.approx(0.35)
    assert point["recall"] == 1.0 and point["precision"] == pytest.approx(2 / 3)

    thr_half, _ = threshold_for_recall(y, p, recall_target=0.5)
    assert thr_half >= thr  # a looser recall target never needs a lower cut-off


def test_threshold_recall_is_actually_reached_on_larger_data():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    p = np.clip(0.2 * y + rng.random(5000) * 0.8, 0, 1)
    thr, _ = threshold_for_recall(y, p, 0.9)
    recall = ((p >= thr) & (y == 1)).sum() / y.sum()
    assert recall >= 0.9


def test_threshold_fallbacks():
    assert threshold_for_recall(np.zeros(4), np.array([.1, .2, .3, .4]), 0.9)[0] == DEFAULT_THRESHOLD
    thr, _ = threshold_for_recall(np.array([0, 1, 0, 1]), np.array([.1, np.nan, .3, .9]), 0.5)
    assert 0 <= thr <= 1  # NaN predictions are ignored, not propagated
