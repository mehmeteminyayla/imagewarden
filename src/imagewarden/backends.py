"""Image generation on a single worker, with a deterministic CPU test backend."""

import gc
import time
from typing import Protocol

import numpy as np
from PIL import Image, ImageFilter

from .config import Release
from .quality import REVISION as SCORER_REVISION
from .quality import is_degenerate
from .safety import REVISION as SAFETY_REVISION
from .safety import SafetyClassifier, is_blocked

WeightsKey = tuple[str, str, str]


class GenerationTimeout(TimeoutError):
    pass


class GenerationFailed(RuntimeError):
    pass


class ImageBackend(Protocol):
    def fetch(self, release: Release) -> None: ...
    def prepare(self, release: Release) -> None: ...
    def generate(
        self, release: Release, prompt: str, seed: int, deadline: float
    ) -> Image.Image: ...
    def drop(self, weights_key: WeightsKey) -> None: ...
    def env_key(self) -> str: ...


class FakeBackend:
    def __init__(
        self,
        *,
        failure=(),
        delay=None,
        blur=None,
        clock=time.perf_counter,
        wait=time.sleep,
    ):
        self.failure = set(failure)
        self.delay = delay or {}
        self.blur = blur or {}
        self.clock = clock
        self.wait = wait

    def fetch(self, release: Release) -> None:
        pass

    def prepare(self, release: Release) -> None:
        pass

    def drop(self, weights_key: WeightsKey) -> None:
        pass

    def env_key(self) -> str:
        return "fake"

    def generate(
        self, release: Release, prompt: str, seed: int, deadline: float
    ) -> Image.Image:
        if release.id in self.failure:
            raise GenerationFailed("Simulated generation failure")
        delay = self.delay.get(release.id, 0)
        if delay:
            self.wait(min(delay, max(0, deadline - self.clock())))
        if self.clock() >= deadline:
            raise GenerationTimeout
        pixels = np.random.default_rng(seed).integers(
            0, 256, (release.height, release.width, 3), dtype=np.uint8
        )
        image = Image.fromarray(pixels)
        radius = self.blur.get(release.id, 0)
        return image.filter(ImageFilter.GaussianBlur(radius)) if radius else image


class DiffusersBackend:
    def __init__(
        self,
        classifier: SafetyClassifier,
        placement: str = "gpu",
        threshold: float = 0.5,
        golden_digest: str = "none",
    ):
        self.classifier = classifier
        self.golden_digest = golden_digest
        self.threshold = threshold
        self.placement = placement
        self._pipes = {}
        self._active = None

    def env_key(self) -> str:
        import diffusers
        import torch
        import transformers

        # Scores are comparable only if everything that can change them is equal.
        return "|".join(
            (
                torch.cuda.get_device_name(),
                f"torch={torch.__version__}",
                f"diffusers={diffusers.__version__}",
                f"transformers={transformers.__version__}",
                f"placement={self.placement}",
                f"safety={SAFETY_REVISION}",
                f"scorer={SCORER_REVISION}",
                f"golden={self.golden_digest}",
            )
        )

    def fetch(self, release: Release) -> None:
        from diffusers import DiffusionPipeline

        if release.weights_key not in self._pipes:
            DiffusionPipeline.download(release.repo, revision=release.revision)

    def drop(self, weights_key: WeightsKey) -> None:
        if self._active == weights_key:
            self._active = None
        self._pipes.pop(weights_key, None)
        gc.collect()

    def prepare(self, release: Release) -> None:
        import torch

        key = release.weights_key
        if self._active == key:
            return
        if self._active is not None:
            current = self._pipes[self._active]
            if self.placement == "offload":
                current.remove_all_hooks()
            current.to("cpu")
            self._active = None
        try:
            self._activate(release)
            return
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            if self._active != key:
                self.drop(key)
        torch.cuda.empty_cache()
        raise GenerationFailed("Out of memory preparing release")

    def _activate(self, release: Release) -> None:
        import torch
        from diffusers import DiffusionPipeline

        key = release.weights_key
        new = key not in self._pipes
        if new:
            if len(self._pipes) >= 2:
                raise GenerationFailed(
                    "Drop the inactive pipeline before loading another"
                )
            self._pipes[key] = DiffusionPipeline.from_pretrained(
                release.repo,
                revision=release.revision,
                dtype=getattr(torch, release.dtype),
            )
        pipe = self._pipes[key]
        if self.placement == "offload":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        if new:
            for seed in (0, 1):
                image = self.generate(
                    release, "A ceramic vase on a wooden table", seed, float("inf")
                )
                is_blocked(self.classifier, image, self.threshold)
                if is_degenerate(image):
                    raise GenerationFailed("Degenerate warm-up image")
        self._active = key

    def generate(
        self, release: Release, prompt: str, seed: int, deadline: float
    ) -> Image.Image:
        import torch

        def check_deadline(pipe, step, timestep, kwargs):
            if time.perf_counter() >= deadline:
                raise GenerationTimeout
            return kwargs

        pipe = self._pipes[release.weights_key]
        try:
            image = pipe(
                prompt=prompt,
                generator=torch.Generator("cpu").manual_seed(seed),
                num_inference_steps=release.steps,
                guidance_scale=release.guidance_scale,
                width=release.width,
                height=release.height,
                callback_on_step_end=check_deadline,
            ).images[0]
        except torch.cuda.OutOfMemoryError:
            pass
        except Exception:
            # An aborted call skips diffusers' own offload cleanup.
            pipe.maybe_free_model_hooks()
            raise
        else:
            if time.perf_counter() >= deadline:
                raise GenerationTimeout
            return image
        pipe.maybe_free_model_hooks()
        gc.collect()
        torch.cuda.empty_cache()
        raise GenerationFailed("Out of memory during generation")
