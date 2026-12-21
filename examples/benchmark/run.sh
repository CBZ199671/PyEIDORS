#!/usr/bin/env bash
# Run both implementations inside the classic PyEIDORS image.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
cd "$here/../.."
source docker/runtime.env
docker run --rm --pull=never --network none -i --platform linux/amd64 --workdir /tmp \
    --env PYTHONPATH=/pyeidors/src \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    --env OMP_NUM_THREADS=1 \
    --env NUMEXPR_NUM_THREADS=1 \
    --env MPLBACKEND=Agg \
    -v "$PWD/src:/pyeidors/src:ro" \
    -v "$PWD/eit_meshes:/pyeidors/eit_meshes:ro" \
    -v "$PWD/examples/eithost/case/paper_inputs.h5:/measurements.h5:ro" \
    "$CLASSIC_IMAGE" /opt/final_venv/bin/python -u - < "$here/compare.py"
