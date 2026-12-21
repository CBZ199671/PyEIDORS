#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The WSL relay needs Python's standard library only, no pip/uv installation.
export PYTHONPATH="$PWD/src"
exec python3 -B -S -u -m pyeidors.eithost.docker "$@"
