from positional_probe.config import FOLDS, LABELS, config_hash, load_config, rng


def test_defaults_and_overrides(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"data.limit": 12, "model.quant": "none"})
    assert cfg.data.limit == 12 and cfg.model.quant == "none"
    assert cfg.probe.n_splits == 2 and cfg.prompt.min_label_mass == 0.0
    assert cfg.steer.layer_offsets == [-4, 0, 4] and cfg.steer.selection_folds == [0]
    assert cfg.eval.rs_samples == 3 and cfg.eval.rs_temperature == 1.0


def test_hard_defaults_without_yaml_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel:\n  name: m\n")
    cfg = load_config(p)
    assert cfg.probe.n_splits == 5 and cfg.prompt.min_label_mass == 0.5
    assert cfg.steer.selection_folds == [0, 1] and cfg.probe.n_boot == 2000
    assert len(cfg.probe.ridge_alphas) == 9 and cfg.prompt.label_candidates == []


def test_config_hash_changes_with_content():
    a = load_config("configs/tiny_test.yaml")
    b = load_config("configs/tiny_test.yaml", {"seed": 1})
    assert config_hash(a) != config_hash(b)
    assert config_hash(a) == config_hash(load_config("configs/tiny_test.yaml"))
    assert len(config_hash(a)) == 12


def test_rng_purposes_independent():
    cfg = load_config("configs/tiny_test.yaml")
    assert rng(cfg, LABELS).integers(1e9) != rng(cfg, FOLDS).integers(1e9)
    assert rng(cfg, LABELS).integers(1e9) == rng(cfg, LABELS).integers(1e9)
