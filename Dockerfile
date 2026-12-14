# Build from this module repository. See README for dist/container/ inputs.
# Only the reviewed SDK and dependency wheels are visible to pip, including
# the isolated PEP 517 build. A missing or incompatible SDK must fail the build.
FROM python:3.12-slim AS build
WORKDIR /build
COPY pyproject.toml ./
COPY src/memory_module/ ./src/memory_module/
COPY dist/container/*.whl /wheels/
# The default source build still enforces pyproject.toml. To consume a
# coordinated release pair instead, supply BOTH reviewed SHA-256 values.
ARG VADE_SDK_SHA256
ARG VADE_MODULE_SHA256
RUN set -eu; set -- /wheels/vade_sdk-*.whl; \
    test "$#" -eq 1 && test -f "$1" || { echo "Expected exactly one Vade SDK wheel" >&2; exit 1; }; \
    sdk="$1"; module='.[core]'; set -- /wheels/*_module-*.whl; \
    if [ -f "$1" ] || [ -n "${VADE_SDK_SHA256:-}${VADE_MODULE_SHA256:-}" ]; then \
        test "$#" -eq 1 && test -f "$1" || { echo "Expected exactly one module wheel" >&2; exit 1; }; \
        case "$1" in /wheels/memory_module-*.whl) ;; *) echo "Unexpected module wheel" >&2; exit 1;; esac; \
        test "$(sha256sum "$sdk" | cut -d ' ' -f1)" = "${VADE_SDK_SHA256:?missing SDK digest}" || { echo "SDK digest mismatch" >&2; exit 1; }; \
        test "$(sha256sum "$1" | cut -d ' ' -f1)" = "${VADE_MODULE_SHA256:?missing module digest}" || { echo "Module digest mismatch" >&2; exit 1; }; \
        module="$1[core]"; \
    fi; \
    python -m pip install --no-cache-dir --no-index --find-links=/wheels \
        --target=/opt/module "$sdk" "$module"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/module:/opt/vade-protocol \
    MODULE_KEY_PATH=/data/module.key \
    VADE_DATA_DIR=/data \
    MEMORY_DATA_DIR=/data
WORKDIR /app
COPY --from=build /opt/module /opt/module
COPY manifest.json ./
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin vade \
    && mkdir -p /data && chown -R 10001:10001 /data

# --check uses the offline manifest, not an upstream or the data-plane listener.
# For --core, mount the matching Linux C-01 Python/native binding read-only at
# /opt/vade-protocol and provide the allowlisted identity via persistent /data.
USER 10001:10001
RUN python -m pip check && python -c 'import json, subprocess, sys; \
expected = json.load(open("manifest.json", encoding="utf-8")); \
actual = json.loads(subprocess.check_output([sys.executable, "-m", "memory_module", "--check"])); \
sys.exit(0 if expected == actual else "Installed module does not match manifest.json")'
VOLUME ["/data"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "memory_module"]
CMD ["--core", "wss://core:8443"]
