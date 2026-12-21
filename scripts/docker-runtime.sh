#!/usr/bin/env bash
# Print exactly one image name on stdout. A worker only inspects local images.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
source "$root/docker/runtime.env"
mode="${PYEIDORS_RUNTIME:-auto}"
cli="${PYEIDORS_DOCKER_CLI:-docker}"
if [[ -z "${PYEIDORS_DOCKER_CLI:-}" && -n "${WSL_DISTRO_NAME:-}" && ! -S /var/run/docker.sock && -z "${DOCKER_HOST:-}" ]] && command -v docker.exe >/dev/null; then
    cli=docker.exe
fi
if ! command -v "$cli" >/dev/null; then
    echo "Docker is missing. Use the Windows portable app or install Docker with Linux containers." >&2
    exit 2
fi
if [[ "${1:-}" == cli ]]; then printf '%s\n' "$cli"; exit 0; fi
native_path() {
    if [[ "$cli" == *.exe ]]; then wslpath -w "$1"; else printf '%s\n' "$1"; fi
}
has_image() {
    "$cli" image inspect "$1" >/dev/null 2>&1
}
case "$mode" in
  auto|slim|classic) ;;
  *) echo "PYEIDORS_RUNTIME must be auto, slim or classic" >&2; exit 2 ;;
esac
archive="$root/runtime/$OFFLINE_ARCHIVE"
image="$SLIM_IMAGE"
if [[ "$mode" == classic ]]; then image="$CLASSIC_IMAGE"; fi
if ! has_image "$image"; then
    if [[ "$mode" == auto && ( "${1:-}" == cached || ! -f "$archive" ) ]] && has_image "$CLASSIC_IMAGE"; then
        printf '%s\n' "$CLASSIC_IMAGE"
        exit 0
    fi
    if [[ "${1:-}" == cached ]]; then
        echo "No ready PyEIDORS Docker image. Run bash scripts/install-eithost.sh docker first." >&2
        exit 2
    fi
    if [[ "$("$cli" info --format '{{.OSType}}' | tr -d '\r')" != linux ]]; then
        echo "Start Docker and select Linux containers." >&2
        exit 2
    fi
    if [[ "$mode" == classic ]]; then
        "$cli" pull --platform linux/amd64 "$image" >&2
    elif [[ -f "$archive" ]]; then
        echo "Loading the bundled PyEIDORS CPU image..." >&2
        "$cli" load --input "$(native_path "$archive")" >&2
    else
        echo "Building the small CPU environment from pinned Python wheels..." >&2
        "$cli" build --platform linux/amd64 --file "$(native_path "$root/docker/Dockerfile.eithost")" --tag "$image" "$(native_path "$root")" >&2
    fi
    has_image "$image" || { echo "Expected image missing after setup: $image" >&2; exit 2; }
fi
printf '%s\n' "$image"
