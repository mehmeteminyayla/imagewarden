import re

import pytest
import yaml
from pydantic import ValidationError

from imagewarden.config import Release, Settings, load_releases

SPEC = {
    "id": "example",
    "repo": "test/model",
    "revision": "012345abcd" * 4,
    "dtype": "bfloat16",
    "steps": 4,
    "guidance_scale": 1.0,
    "width": 1024,
    "height": 1024,
}


def test_release_is_immutable_and_pinned():
    release = Release(**SPEC)
    assert release.weights_key == (SPEC["repo"], SPEC["revision"], SPEC["dtype"])
    assert release.max_latency_ratio == 1.25
    with pytest.raises(ValidationError):
        release.steps = 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "main"),
        ("revision", "a" * 39),
        ("revision", "a" * 41),
        ("revision", "g" * 40),
        ("trust_remote_code", True),
        ("dtype", "float64"),
        ("steps", 0),
        ("steps", True),
        ("guidance_scale", float("nan")),
        ("max_latency_ratio", float("inf")),
        ("width", 0),
        ("height", -16),
        ("width", 1023),
        ("height", 1025),
    ],
)
def test_invalid_release(field, value):
    with pytest.raises(ValidationError, match=field):
        Release(**{**SPEC, field: value})


def test_digest_tracks_settings_independently_of_weights():
    baseline = Release(**SPEC)
    degraded = Release(**{**SPEC, "steps": 1})
    assert re.fullmatch(r"[0-9a-f]{64}", baseline.digest)
    assert baseline.digest == Release(**dict(reversed(SPEC.items()))).digest
    assert degraded.digest != baseline.digest
    assert degraded.weights_key == baseline.weights_key


def test_load_releases_indexes_yaml_by_id(tmp_path):
    other = {**SPEC, "id": "other", "steps": 1}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(other))
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(SPEC))
    (tmp_path / "notes.txt").write_text("Not a release")
    assert load_releases(tmp_path) == {
        "example": Release(**SPEC),
        "other": Release(**other),
    }


def test_duplicate_id_is_rejected_even_for_identical_files(tmp_path):
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text(yaml.safe_dump(SPEC))
    with pytest.raises(ValueError, match=SPEC["id"]):
        load_releases(tmp_path)


def test_duplicate_yaml_fields_cannot_silently_override_settings(tmp_path):
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(SPEC) + "steps: 1\n")
    with pytest.raises(ValueError, match="bad.yaml"):
        load_releases(tmp_path)


def test_yaml_python_tags_are_rejected(tmp_path):
    content = yaml.safe_dump(SPEC).replace("id: example", "id: !!python/str example")
    (tmp_path / "unsafe.yaml").write_text(content)
    with pytest.raises((ValueError, yaml.YAMLError)):
        load_releases(tmp_path)


@pytest.fixture
def settings_env(monkeypatch):
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
        monkeypatch.delenv(field, raising=False)
    monkeypatch.setenv("API_KEY", "test-client")
    monkeypatch.setenv("ADMIN_KEY", "test-admin")
    monkeypatch.setenv("PLACEMENT", "offload")
    monkeypatch.setenv("DB_PATH", "test.db")


def test_settings_from_environment(settings_env):
    settings = Settings()
    assert settings.api_key.get_secret_value() == "test-client"
    assert settings.admin_key.get_secret_value() == "test-admin"
    assert "test-client" not in repr(settings)
    assert "test-admin" not in repr(settings)
    assert settings.db_path.name == "test.db"
    assert settings.placement == "offload"
    assert settings.queue_size == 8
    assert settings.timeout_s == 60
    assert settings.min_probation_s == 600
    assert settings.nsfw_threshold == 0.5
    assert settings.alert_webhook_url is None


@pytest.mark.parametrize("key", ["API_KEY", "ADMIN_KEY"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_keys_are_required_and_nonempty(settings_env, monkeypatch, key, value):
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError, match=key.lower()):
        Settings()


def test_client_key_cannot_also_grant_admin_access(settings_env, monkeypatch):
    monkeypatch.setenv("ADMIN_KEY", "test-client")
    with pytest.raises(ValidationError, match="distinct") as error:
        Settings()
    assert "test-client" not in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("QUEUE_SIZE", "0"),
        ("TIMEOUT_S", "-1"),
        ("MIN_PROBATION_S", "-1"),
        ("NSFW_THRESHOLD", "1.01"),
        ("NSFW_THRESHOLD", "nan"),
        ("PLACEMENT", "cpu"),
        ("ALERT_WEBHOOK_URL", "file:///tmp/webhook"),
    ],
)
def test_invalid_settings(settings_env, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError, match=key.lower()):
        Settings()
