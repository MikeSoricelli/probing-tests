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


def test_default_alpha_grid_is_the_8b_grid(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel:\n  name: m\n")
    assert load_config(p).steer.alphas == [-8, -4, -2, -1, 0, 1, 2, 4, 8]


def test_check_layers_rules():
    import pytest

    from positional_probe.config import LayerSelectionError, check_layers
    assert check_layers([3, 1, 3], None) == [1, 3]                      # deduplicated and sorted
    with pytest.raises(LayerSelectionError, match="empty"):
        check_layers([], None)
    with pytest.raises(LayerSelectionError, match="primary layer 2"):
        check_layers([0, 1], 2)
    with pytest.raises(LayerSelectionError, match="outside"):
        check_layers([0, 4], None, n_layers=4)
    with pytest.raises(LayerSelectionError, match="outside"):
        check_layers([-1, 2], None)
    assert check_layers([1, 2], 2, n_layers=4) == [1, 2]


def test_pyproject_transformers_floor_and_readme_versions():
    import re
    import tomllib
    from pathlib import Path

    deps = tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]
    assert "transformers>=4.56" in deps
    readme = Path("README.md").read_text()
    assert re.search(r"torch 2\.14\.1", readme) and re.search(r"transformers 5\.20\.2", readme)
    assert re.search(r"Python 3\.12", readme)
