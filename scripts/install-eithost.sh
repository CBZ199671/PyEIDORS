#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-docker}" in
  docker)
    export PYTHONPATH="$PWD/src"
    if ! command -v python3 >/dev/null || ! python3 -B -S -c 'import sys; sys.exit(sys.version_info < (3,10))'; then
        echo "EitHost's WSL bridge needs Python 3.10 or newer (standard library only)." >&2
        exit 2
    fi
    bash scripts/docker-runtime.sh prepare >&2
    exec bash scripts/eithost-docker.sh doctor --profile docker-pyeidors-1.5
    ;;
  cpu) ;;
  *) echo "Usage: bash scripts/install-eithost.sh [docker|cpu]" >&2; exit 2 ;;
esac
if command -v uv >/dev/null; then
    if [[ ! -e .venv ]]; then uv venv --python 3.11 .venv; fi
    uv pip install --python .venv/bin/python -r requirements-eithost.txt
else
    if [[ ! -e .venv ]]; then python3 -m venv .venv; fi
    .venv/bin/python -m pip install -r requirements-eithost.txt
fi
bash scripts/eithost.sh doctor --profile cpu-paper
