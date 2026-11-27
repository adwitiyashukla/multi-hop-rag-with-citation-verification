import tomllib

import pytest

from hoprag.config import Config, ConfigError, from_dict, load_config, parse_override
from tests.conftest import ROOT


def test_config_toml_matches_defaults():
    with (ROOT / "config.toml").open("rb") as fh:
        data = tomllib.load(fh)
    assert from_dict(data, ROOT).to_dict() == Config().to_dict()


def test_every_default_field_is_in_config_toml():
    with (ROOT / "config.toml").open("rb") as fh:
        data = tomllib.load(fh)
    for section, values in Config().to_dict().items():
        assert set(values) == set(data[section]), section


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        from_dict({"retrieval": {"top_k": 5}})


def test_unknown_section_is_rejected():
    with pytest.raises(ConfigError, match="unknown config section"):
        from_dict({"retreival": {}})


@pytest.mark.parametrize(
    "data, message",
    [
        ({"bm25": {"k1": "high"}}, "must be a number"),
        ({"chunking": {"max_tokens": 12.5}}, "must be an integer"),
        ({"routing": {"enabled": "yes"}}, "true or false"),
        ({"retrieval": {"fusion": "max"}}, "must be one of"),
        ({"bm25": {"b": 1.5}}, "between"),
        ({"eval": {"beir_datasets": ["msmarco"]}}, "supports"),
        ({"ingest": {"extensions": ["md"]}}, "start with a dot"),
    ],
)
def test_invalid_values(data, message):
    with pytest.raises(ConfigError, match=message):
        from_dict(data)


def test_cross_field_rules():
    with pytest.raises(ConfigError, match="min_tokens"):
        from_dict({"chunking": {"max_tokens": 64, "min_tokens": 64}})
    with pytest.raises(ConfigError, match="fused_k"):
        from_dict({"retrieval": {"fused_k": 5, "final_k": 10}})
    with pytest.raises(ConfigError, match="context_k"):
        from_dict({"retrieval": {"final_k": 4}})
    with pytest.raises(ConfigError, match="api_base"):
        from_dict({"generation": {"backend": "openai", "api_base": "localhost:11434"}})


def test_int_is_accepted_for_float_fields():
    cfg = from_dict({"bm25": {"k1": 1}})
    assert cfg.bm25.k1 == 1.0 and isinstance(cfg.bm25.k1, float)


def test_parse_override_types():
    assert parse_override("retrieval.final_k=20") == ("retrieval.final_k", 20)
    assert parse_override("routing.enabled=false") == ("routing.enabled", False)
    assert parse_override("embedding.backend=hash") == ("embedding.backend", "hash")
    assert parse_override('generation.model="a/b"') == ("generation.model", "a/b")
    with pytest.raises(ConfigError):
        parse_override("nothing")


def test_override_validates_and_keeps_other_values():
    cfg = Config()
    changed = cfg.override({"retrieval.final_k": 20, "routing.enabled": False})
    assert changed.retrieval.final_k == 20
    assert changed.retrieval.fusion == cfg.retrieval.fusion
    assert not changed.routing.enabled
    with pytest.raises(ConfigError):
        cfg.override({"retrieval.final_k": 0})
    with pytest.raises(ConfigError):
        cfg.override({"final_k": 3})


def test_fingerprint_tracks_changes():
    cfg = Config()
    assert cfg.fingerprint() == Config().fingerprint()
    changed = cfg.override({"bm25.k1": 1.2})
    assert changed.fingerprint() != cfg.fingerprint()
    assert changed.fingerprint("chunking") == cfg.fingerprint("chunking")


def test_relative_paths_resolve_next_to_config(tmp_path):
    file = tmp_path / "custom.toml"
    file.write_text('[paths]\ndata_dir = "store"\n', encoding="utf-8")
    cfg = load_config(file, ["cache.enabled=false"])
    assert cfg.data_dir == (tmp_path / "store").resolve()
    assert cfg.index_dir == cfg.data_dir / "index"
    assert cfg.cache.enabled is False


def test_missing_file_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[paths\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
