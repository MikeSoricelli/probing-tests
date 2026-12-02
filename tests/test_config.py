import numpy as np

from positional_probe.config import FOLDS, LABELS, config_hash, load_config, rng


def test_defaults_and_overrides(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"data.limit": 12, "model.quant": "none"})
    assert cfg.data.limit == 12 and cfg.model.quant == "none"
    assert cfg.probe.n_splits == 2
    assert cfg.steer.layer_offsets == [-4, 0, 4] and cfg.steer.selection_folds == [0]
    assert cfg.eval.rs_samples == 3 and cfg.eval.rs_temperature == 1.0


def test_hard_defaults_without_yaml_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel:\n  name: m\n")
    cfg = load_config(p)
    assert cfg.probe.n_splits == 5
    assert cfg.steer.selection_folds == [0, 1] and cfg.probe.n_boot == 2000
    assert cfg.probe.C_grid == [float(c) for c in np.logspace(-4, 2, 7)] and cfg.prompt.label_candidates == []
    assert not hasattr(cfg.probe, "ridge_alphas")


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


def test_default_alpha_grid_is_the_v2_grid(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel:\n  name: m\n")
    assert load_config(p).steer.alphas == [0, 1, 2, 4, 8]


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


def test_v2_defaults():
    cfg = load_config("configs/llama31_8b_v2.yaml")
    assert cfg.generate.max_new_tokens == 512 and cfg.generate.engine == "hf"
    assert cfg.quality.min_label_mass == 0.9 and cfg.quality.drop_budget == 0.05 and cfg.quality.eps == 0.5
    assert cfg.steer.alphas == [0, 1, 2, 4, 8] and cfg.steer.n_random == 2
    assert cfg.probe.primary_position == "pre" and cfg.model.max_prompt_tokens == 6144
    assert cfg.yield_.n_pool == 500 and cfg.yield_.n_test == 100


def test_engine_changes_hash():
    a = load_config("configs/tiny_test.yaml")
    b = load_config("configs/tiny_test.yaml", {"generate.engine": "vllm"})
    assert config_hash(a) != config_hash(b)


def test_yield_key_maps_to_yield_section(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel: {name: m}\nyield: {n_pool: 10}\n")
    assert load_config(p).yield_.n_pool == 10


def test_v2_section_defaults(tmp_path):
    cfg = load_config("configs/llama32_3b_v2.yaml")
    assert cfg.data.pool == ["rb-chat", "rb-chat-hard", "rb-reasoning", "mt-bench"]
    assert cfg.data.test == ["judgebench"] and cfg.data.sample is None
    assert cfg.probe.C_grid[0] == 1e-4 and len(cfg.probe.C_grid) == 7 and cfg.probe.pca_k == [64, 128, 256]
    assert cfg.steer.reporting_folds == [2, 3, 4] and cfg.steer.selection_n == 150
    assert cfg.eval.sampled_n == 200 and cfg.eval.max_hit_limit_pp == 10.0
    assert cfg.yield_.min_positives == 150 and cfg.yield_.reserve_positives == 300


def test_new_purposes_distinct():
    from positional_probe import config as c
    vals = [c.LABELS, c.XY_ASSIGN, c.FOLDS, c.RANDOM_DIRS, c.SAMPLING, c.BOOTSTRAP, c.SHUFFLE,
            c.YIELD_SAMPLE, c.STEER_SETS, c.LEARNING_CURVE, c.MATCH, c.SAMPLED]
    assert vals == list(range(1, 13))


def test_prompt_cfg_has_no_min_label_mass():
    cfg = load_config("configs/tiny_test.yaml")
    assert not hasattr(cfg.prompt, "min_label_mass")
