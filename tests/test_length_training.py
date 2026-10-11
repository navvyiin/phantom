import numpy as np
import pytest


def test_length_head_training_writes_checkpoint_and_metrics(tmp_path):
    pytest.importorskip("torch")
    from phantom.detection.length_training import train_length_regression_head

    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    y = np.exp(3.2 + 0.18 * x[:, 0] - 0.09 * x[:, 1]).astype(np.float32)
    checkpoint = tmp_path / "length_head.pt"
    result = train_length_regression_head(
        x[:32], y[:32], x[32:], y[32:], output_path=checkpoint,
        epochs=3, batch_size=8, hidden_features=16, dropout=0.0, seed=9,
    )
    assert checkpoint.exists()
    assert (tmp_path / "length_head.pt.metrics.json").exists()
    assert result["validation_mae_m"] >= 0
    assert result["validation_rmse_m"] >= 0
    assert result["empirical_90pct_aleatoric_interval_coverage"] in (0.0, 0.25, 0.5, 0.75, 1.0)
