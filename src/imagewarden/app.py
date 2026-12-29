"""HTTP interface for a single imagewarden worker."""

import asyncio
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, SecretStr

from .config import Settings, load_releases
from .engine import Engine, JobError, QueueFull
from .registry import InvalidTransition


class ImageRequest(BaseModel, extra="forbid", strict=True):
    prompt: str = Field(min_length=1, max_length=1000)
    seed: int | None = Field(default=None, ge=0, lt=2**32)


class Promotion(BaseModel, extra="forbid", strict=True):
    skip_gate: bool = False


def _auth(key: SecretStr):
    expected = key.get_secret_value().encode()

    async def check(request: Request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.encode(), expected
        ):
            raise HTTPException(401, "unauthorized")

    return Depends(check)


def create_app(
    engine: Engine, settings: Settings, *, release_dir: Path | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        engine.start()
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(lifespan=lifespan)
    client = [_auth(settings.api_key)]
    admin = [_auth(settings.admin_key)]

    @app.exception_handler(HTTPException)
    async def unauthorized(request, exc):
        return JSONResponse({"code": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(InvalidTransition)
    async def conflict(request, exc):
        return JSONResponse({"code": "conflict", "reason": str(exc)}, status_code=409)

    @app.exception_handler(JobError)
    async def job_error(request, exc):
        status = {
            "output_blocked": 422,
            "safety_unavailable": 503,
            "timeout": 504,
            "generation_failed": 500,
        }[exc.code]
        return JSONResponse({"code": exc.code}, status_code=status)

    @app.post("/v1/images", dependencies=client)
    async def generate(request: Request, body: ImageRequest):
        try:
            job = engine.submit(body.prompt, body.seed)
        except QueueFull:
            return JSONResponse(
                {"code": "queue_full"}, status_code=429, headers={"Retry-After": "1"}
            )

        # FastAPI already consumed the body. The next ASGI event is disconnect.
        disconnected = asyncio.create_task(request.receive())
        result = asyncio.wrap_future(job)
        try:
            await asyncio.wait(
                (disconnected, result), return_when=asyncio.FIRST_COMPLETED
            )
            if not result.done():
                return Response(status_code=499)
            return result.result()
        finally:
            disconnected.cancel()
            if not result.done():
                job.cancel()
                result.cancel()

    @app.get("/v1/releases", dependencies=client)
    def releases():
        states = engine.registry.states()
        # Select from one snapshot so a simultaneous rollback cannot split the response.
        by_status = {status: release for release, status in states.items()}
        serving = by_status.get("probation", by_status.get("stable"))
        return {"releases": states, "serving": serving}

    @app.post(
        "/admin/releases/{release_id}/promote", dependencies=admin, status_code=202
    )
    def promote(release_id: str, body: Promotion):
        if release_dir is not None:
            try:
                release = load_releases(release_dir).get(release_id)
            except (OSError, ValueError) as exc:
                raise InvalidTransition("Cannot load release definitions") from exc
            if release is None:
                raise InvalidTransition("Missing release definition")
            engine.registry.register(release)
            engine.fetch(release)
        engine.promote(release_id, body.skip_gate)
        return {"release_id": release_id}

    @app.post("/admin/rollback", dependencies=admin)
    def rollback():
        return {"release_id": engine.rollback()}

    @app.get("/admin/events", dependencies=admin)
    def events():
        return engine.registry.events()

    @app.get("/healthz")
    async def health():
        return Response(status_code=200 if engine.alive else 503)

    @app.get("/readyz")
    async def ready():
        return Response(status_code=200 if engine.ready else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(engine.metrics.render(), media_type=CONTENT_TYPE_LATEST)

    return app
