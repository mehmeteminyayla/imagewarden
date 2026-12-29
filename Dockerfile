FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /usr/local/bin/uv

WORKDIR /opt/imagewarden
COPY pyproject.toml uv.lock LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src/imagewarden/*.py ./src/imagewarden/
RUN uv sync --locked --no-dev --no-editable --no-cache
COPY golden/prompts.jsonl golden/LICENSE.md ./golden/
COPY releases/*.yaml ./releases/

RUN groupadd --gid 10001 imagewarden \
    && useradd --create-home --uid 10001 --gid 10001 imagewarden \
    && install -d -o 10001 -g 10001 /models /workspace \
    && ln -s /opt/imagewarden/golden /opt/imagewarden/releases /workspace/

ARG IMAGEWARDEN_COMMIT
ENV IMAGEWARDEN_COMMIT=${IMAGEWARDEN_COMMIT} \
    PATH="/opt/imagewarden/.venv/bin:${PATH}" \
    HF_HOME=/models
WORKDIR /workspace
VOLUME ["/models", "/workspace"]
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["imagewarden"]
CMD ["serve", "--host", "0.0.0.0"]
