#!/usr/bin/env bash
# Run from any directory after extracting the complete repository or review ZIP.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
sub=eithost-1.5
for flag in "$@"; do if [[ "$flag" == --paper ]]; then sub=paper-1.5; fi; done
for ((pos=1; pos<=$#; pos++)); do
    case "${!pos}" in
        --archive-kriging) sub="$sub-archive" ;;
        --plane|--block)
            next=$((pos+1)); value="${!next:-}"
            if [[ "$value" =~ ^(lower|upper|[0-9]+)$ ]]; then sub="$sub-$value"; fi ;;
    esac
done
out="${OUTPUT_DIR:-$root/results/$sub}"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd -P)"
cli="$(bash "$root/scripts/docker-runtime.sh" cli)"
native_path() {
    if [[ "$cli" == *.exe ]]; then wslpath -w "$1"; else printf '%s\n' "$1"; fi
}
image="$(bash "$root/scripts/docker-runtime.sh" prepare)"
echo "PyEIDORS runtime: $image"
args=(run --rm --pull=never --platform linux/amd64 --network none --workdir /tmp
    --volume "$(native_path "$root/src"):/pyeidors/src:ro" --volume "$(native_path "$root/eit_meshes"):/pyeidors/eit_meshes:ro"
    --volume "$(native_path "$root/examples/eithost"):/pyeidors/examples/eithost:ro" --volume "$(native_path "$out"):/out"
    --env "PYEIDORS_RUNTIME_LABEL=$image" --env PYTHONPATH=/pyeidors/src --env PYTHONDONTWRITEBYTECODE=1
    --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1
    --user "$(id -u):$(id -g)")
params=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --paper|--no-reference|--archive-kriging) params+=("$1"); shift ;;
        --archive)
            archive="$(cd -- "${2:?Data directory required}" && pwd -P)"
            args+=(--volume "$(native_path "$archive"):/archive:ro")
            params+=(--archive /archive)
            shift 2 ;;
        --plane|--block|--single|--lower|--upper|--layers|--height|--neighbors|--axial-range-factor)
            params+=("$1" "${2:?value required}")
            shift 2 ;;
        *) echo "Usage: bash run.sh [--paper [--plane lower|upper] [--no-reference] [--archive-kriging]] [--archive DATA] [--block N [--single FILE | --lower FILE --upper FILE]] [--layers 5] [--height 2] [--neighbors 3|8] [--axial-range-factor 1]" >&2; exit 2 ;;
    esac
done
"$cli" "${args[@]}" "$image" /opt/final_venv/bin/python -u \
    /pyeidors/examples/eithost/reproduce.py --output /out "${params[@]}"
printf 'Open %s/index.html\n' "$out"
