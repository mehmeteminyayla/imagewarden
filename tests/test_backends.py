import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from imagewarden.backends import (
    DiffusersBackend,
    FakeBackend,
    GenerationFailed,
    GenerationTimeout,
)
from imagewarden.config import Release
from imagewarden.quality import REVISION as SCORER_REVISION
from imagewarden.safety import REVISION as SAFETY_REVISION

MODEL = Release(
    id="base",
    repo="test/model",
    revision="a" * 40,
    dtype="bfloat16",
    steps=4,
    guidance_scale=1.0,
    width=64,
    height=48,
)


def test_seeded_pattern_and_per_release_behaviors():
    now = [0.0]
    backend = FakeBackend(
        failure={"fail"},
        delay={"base": 1},
        blur={"blur": 2},
        clock=lambda: now[0],
        wait=lambda t: now.__setitem__(0, now[0] + t),
    )
    image = backend.generate(MODEL, "fruit", 5, 3)
    assert image.size == (64, 48)
    assert image.tobytes() == backend.generate(MODEL, "fruit", 5, 3).tobytes()
    assert now[0] == 2
    with pytest.raises(GenerationTimeout):
        backend.generate(MODEL, "fruit", 5, 2.5)
    with pytest.raises(GenerationFailed):
        backend.generate(MODEL.model_copy(update={"id": "fail"}), "fruit", 5, 5)
    assert (
        backend.generate(
            MODEL.model_copy(update={"id": "blur"}), "fruit", 5, 5
        ).tobytes()
        != image.tobytes()
    )


def test_pipeline_reuse_offload_warmups_and_deadline(monkeypatch):
    calls = []

    class Pipeline:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            calls.append((repo, kwargs))
            return Pipeline()

        def enable_model_cpu_offload(self):
            calls.append("activate")

        def remove_all_hooks(self):
            calls.append("unhook")

        def to(self, device):
            calls.append(device)

        def maybe_free_model_hooks(self):
            calls.append("free")

        def __call__(self, **kwargs):
            calls.append(kwargs["num_inference_steps"])
            assert kwargs["width"] == 64 and kwargs["height"] == 48
            assert kwargs["guidance_scale"] == 1.0
            assert kwargs["callback_on_step_end"](self, 0, 0, {}) == {}
            return SimpleNamespace(
                images=[FakeBackend().generate(MODEL, "", 1, float("inf"))]
            )

    class Check:
        def nsfw_probability(self, image):
            assert isinstance(image, Image.Image)
            calls.append("checked")
            return 0.0

    monkeypatch.setitem(
        sys.modules, "diffusers", SimpleNamespace(DiffusionPipeline=Pipeline)
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            bfloat16="bf",
            Generator=lambda device: SimpleNamespace(manual_seed=lambda s: s),
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError),
        ),
    )
    backend = DiffusersBackend(Check(), placement="offload")
    backend.prepare(MODEL)
    variant = MODEL.model_copy(update={"id": "one", "steps": 1})
    backend.prepare(variant)
    backend.generate(variant, "test", 123, float("inf"))
    assert calls == [
        ("test/model", {"revision": "a" * 40, "dtype": "bf"}),
        "activate",
        4,
        "checked",
        4,
        "checked",
        1,
    ]
    with pytest.raises(GenerationTimeout):
        backend.generate(variant, "test", 123, 0)
    # diffusers does not clean up after a timeout, so the backend has to.
    assert calls[-1] == "free"
    other = MODEL.model_copy(update={"revision": "b" * 40})
    backend.prepare(other)
    assert ["unhook", "cpu"] == calls[-8:-6]
    backend.prepare(MODEL)
    assert calls[-3:] == ["unhook", "cpu", "activate"]
    backend.drop(other.weights_key)

    def broken_classifier(image):
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(backend.classifier, "nsfw_probability", broken_classifier)
    with pytest.raises(RuntimeError, match="classifier unavailable"):
        backend.prepare(other)
    with pytest.raises(RuntimeError, match="classifier unavailable"):
        backend.prepare(other)


def test_out_of_memory_frees_offloaded_modules(monkeypatch):
    freed = []

    class Pipeline:
        def maybe_free_model_hooks(self):
            freed.append(True)

        def __call__(self, **kwargs):
            raise MemoryError

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Generator=lambda device: SimpleNamespace(manual_seed=lambda s: s),
            cuda=SimpleNamespace(
                OutOfMemoryError=MemoryError, empty_cache=lambda: None
            ),
        ),
    )
    backend = DiffusersBackend(None, placement="offload")
    backend._pipes[MODEL.weights_key] = Pipeline()
    with pytest.raises(GenerationFailed):
        backend.generate(MODEL, "test", 1, float("inf"))
    assert freed


def test_environment_key_covers_everything_that_changes_a_score(monkeypatch):
    def key(placement="gpu", golden="a", transformers="5"):
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(
                __version__="2", cuda=SimpleNamespace(get_device_name=lambda: "L4")
            ),
        )
        monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(__version__="0"))
        monkeypatch.setitem(
            sys.modules, "transformers", SimpleNamespace(__version__=transformers)
        )
        return DiffusersBackend(
            None, placement=placement, golden_digest=golden
        ).env_key()

    assert key() == key()
    variants = [key(), key(placement="offload"), key(golden="b"), key(transformers="6")]
    assert len(set(variants)) == 4
    assert SAFETY_REVISION in key() and SCORER_REVISION in key()


def test_fetch_downloads_only_unloaded_pinned_weights(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            DiffusionPipeline=SimpleNamespace(
                download=lambda repo, **kwargs: calls.append((repo, kwargs))
            )
        ),
    )
    backend = DiffusersBackend(None)
    backend.fetch(MODEL)
    backend._pipes[MODEL.weights_key] = object()
    backend.fetch(MODEL)
    assert calls == [("test/model", {"revision": "a" * 40})]
