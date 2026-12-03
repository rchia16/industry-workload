import numpy as np
import pandas as pd
import torch

from trainer import fit_classifier
from evaluator import predict_ds003838_probabilities


def test_eegnet_training_checkpoint_and_replay(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    rows = []
    for subject in range(4):
        for label in (0, 1):
            for i in range(2):
                path = tmp_path / f"{subject}_{label}_{i}.npy"
                np.save(path, rng.normal(size=(2, 1000)).astype(np.float32)*1e-6)
                rows.append({"subject": str(subject), "task": "task", "label": label,
                             "sample_id": path.stem, "eeg_signal": str(path),
                             "eeg_channels": '["Fz", "Pz"]', "eeg_sfreq": 250.})
    data = pd.DataFrame(rows)
    fitted = fit_classifier(data, (), {"model": "eegnet", "epochs": 1,
                                      "inner_folds": 2, "device": "cpu"})
    assert len(fitted["history"]) == 1
    assert not set(fitted["gradient_participants"]) & set(fitted["validation_participants"])
    a = predict_ds003838_probabilities(data, fitted)
    b = predict_ds003838_probabilities(data, fitted)
    assert a.shape == (len(data), 2)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a.sum(axis=1), 1, atol=1e-6)
    import pytest
    wrong = data.copy()
    wrong["eeg_channels"] = '["Pz", "Fz"]'
    with pytest.raises(ValueError, match="channel order"):
        predict_ds003838_probabilities(wrong, fitted)
