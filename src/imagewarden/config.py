"""Validated model releases and process settings."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Release(BaseModel, frozen=True, extra="forbid", strict=True, allow_inf_nan=False):
    """A pinned model and the generation settings evaluated together."""

    id: str = Field(pattern=r"\S")
    repo: str = Field(pattern=r"\S")
    revision: str = Field(pattern=r"^[0-9a-fA-F]{40}$")
    dtype: Literal["bfloat16", "float16", "float32"]
    steps: int = Field(gt=0)
    guidance_scale: float = Field(ge=0)
    width: int = Field(gt=0, multiple_of=16)
    height: int = Field(gt=0, multiple_of=16)
    max_latency_ratio: float = Field(default=1.25, gt=0)

    @property
    def weights_key(self) -> tuple[str, str, str]:
        return self.repo, self.revision, self.dtype

    @property
    def digest(self) -> str:
        """Hash validated content independently of YAML formatting and field order."""
        content = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


class _ReleaseLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep=deep)
        # PyYAML normally keeps only the last value of a repeated field.
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML field")
        return mapping


def load_releases(directory: Path) -> dict[str, Release]:
    """Read one release per YAML file, refusing ambiguous release IDs."""
    releases: dict[str, Release] = {}
    for path in sorted(directory.iterdir()):
        if path.suffix not in {".yaml", ".yml"} or not path.is_file():
            continue
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ReleaseLoader)
            release = Release.model_validate(data)
        except (yaml.YAMLError, ValueError) as exc:
            raise ValueError(f"Invalid release in {path}: {exc}") from exc
        if release.id in releases:
            raise ValueError(f"Duplicate release ID {release.id!r} in {path}")
        releases[release.id] = release
    return releases


class Settings(BaseSettings):
    """Process-wide settings, read from environment variables at startup."""

    model_config = SettingsConfigDict(hide_input_in_errors=True, allow_inf_nan=False)

    api_key: SecretStr
    admin_key: SecretStr
    db_path: Path = Path("imagewarden.db")
    queue_size: int = Field(default=8, gt=0)
    timeout_s: float = Field(default=60, gt=0)
    min_probation_s: float = Field(default=600, ge=0)
    placement: Literal["gpu", "offload"] = "gpu"
    nsfw_threshold: float = Field(default=0.5, ge=0, le=1)
    alert_webhook_url: AnyHttpUrl | None = Field(default=None, repr=False)

    @field_validator("api_key", "admin_key")
    @classmethod
    def require_nonblank_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Key must not be blank")
        return value

    @model_validator(mode="after")
    def separate_client_and_admin_access(self) -> Self:
        if self.api_key == self.admin_key:
            raise ValueError("API_KEY and ADMIN_KEY must be distinct")
        return self
