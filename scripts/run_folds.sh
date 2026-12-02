#!/usr/bin/env bash
# Run the leave-one-animal-out experiment, one process per fold, on the training pod.
#
#   bash scripts/run_folds.sh <data-dir> <out-dir> <models> <seeds> <epochs> <workers>
set -euo pipefail

DATA_DIR="${1:?data dir}"
OUT_DIR="${2:?out dir}"
MODELS="${3:-persistence,full_var,pca_var,hsd_noctx,hsd_ctx,hsd_full}"
SEEDS="${4:-0,1}"
EPOCHS="${5:-25}"
WORKERS="${6:-20}"

mkdir -p "$OUT_DIR"
export PYTHONPATH=src
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ls "$DATA_DIR"/*cudata.h5 | sed 's#.*/##; s#-cudata.h5##' > "$OUT_DIR/animals.txt"
echo "animals: $(wc -l < "$OUT_DIR/animals.txt")  models: $MODELS  seeds: $SEEDS  epochs: $EPOCHS  workers: $WORKERS"

run_one() {
  animal="$1"
  python -m neurobranch.hsd.experiment \
    --data-dir "$DATA_DIR" \
    --out "$OUT_DIR/${animal}.json" \
    --models "$MODELS" \
    --seeds "$SEEDS" \
    --epochs "$EPOCHS" \
    --folds "$animal" \
    > "$OUT_DIR/${animal}.log" 2>&1
}
export -f run_one
export DATA_DIR OUT_DIR MODELS SEEDS EPOCHS

cat "$OUT_DIR/animals.txt" | xargs -P "$WORKERS" -I{} bash -c 'run_one "$@"' _ {}

python scripts/aggregate_folds.py --folds-dir "$OUT_DIR" --out "$OUT_DIR/../real_loocv.json"
echo "done"
