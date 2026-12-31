"""Training trace checks before resampling the paper comparisons."""
import json

import pytest

import compute_ft_table as ft
import compute_nnunet_case_identical as nn


def test_nnunet_case_scores(tmp_path):
    path = tmp_path / "riga_cup_fold0_seed13.json"
    trace = dict(task="riga_cup", fm="nnunet", fold=0, seed=13, n_test=2,
                 test_ids=["a", "b"], per_case_dice=[0.5, 1.0], mean_dice=0.1)
    path.write_text(json.dumps(trace))
    assert nn._load(path).mean_dice == 0.75
    for bad in ({"test_ids": ["a", "a"]}, {"per_case_dice": [0.9, 1.1]},
                {"per_case_dice": [[0.9], [0.8]]}):
        path.write_text(json.dumps(trace | bad))
        with pytest.raises(ValueError):
            nn._load(path)


@pytest.mark.parametrize("cached", [True, False])
def test_ft_matches_frozen_encoder_and_arm(tmp_path, monkeypatch, cached):
    fm = "resnet18"
    monkeypatch.setattr(ft, "FMS", [fm])
    config = json.loads((ft.REPO / "code/configs/encoder_sources.json").read_text())
    sha = config[fm]["fp32_state_sha256"]
    frozen = tmp_path / "per_case_dice/kvasir" / fm
    mirror = tmp_path / "lr1e-4"
    frozen.mkdir(parents=True)
    (mirror / "kvasir" / fm).mkdir(parents=True)
    identity = (dict(cache_identity={"encoder_checkpoint_sha256": sha}) if cached else
                dict(cache_identity=None, entrypoint="train_frozen_fm.py", initial_state_sha256=sha))
    ref = dict(test_ids=["a", "b"], task="kvasir", fm=fm, run_identity_v2=identity)
    for seed in ft.SEEDS:
        (frozen / f"seed_{seed}.json").write_text(json.dumps(ref | {"seed": seed}))
        path = mirror / "kvasir" / fm / f"seed_{seed}.json"
        trace = ref | dict(seed=seed, regime="full_ft", encoder_lr=1e-4, epochs=30,
                           head_lr=1e-3, run_identity_v2={"initial_state_sha256": sha})
        path.write_text(json.dumps(trace))
    assert len(ft.ft_traces(mirror, "kvasir", tmp_path, "1e-4")) == 4
    for bad in ({"encoder_lr": 1e-5}, {"epochs": 5}, {"regime": "rand_init"},
                {"run_identity_v2": {"initial_state_sha256": "wrong"}}):
        path.write_text(json.dumps(trace | bad))
        with pytest.raises(SystemExit):
            ft.ft_traces(mirror, "kvasir", tmp_path, "1e-4")
