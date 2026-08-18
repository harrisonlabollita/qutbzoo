#!/usr/bin/env bash
# Half-filled dimer crossover as a function of U/t and t_perp/t.
#
# Production (32 calculations):
#   bash examples/sweep_vertical_dimer.sh
# Cheap workflow test (4 calculations):
#   QUICK=1 bash examples/sweep_vertical_dimer.sh

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
PROGRAM="$SCRIPT_DIR/vertical_dimer_cdmft.py"
PYTHON_BIN=${PYTHON_BIN:-python}
MAX_JOBS=${MAX_JOBS:-1}
FORCE=${FORCE:-0}
QUICK=${QUICK:-0}
BETA=${BETA:-10}

if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_JOBS must be a positive integer" >&2
    exit 2
fi

if [[ "$QUICK" == "1" ]]; then
    MODE=quick
    U_VALUES_TEXT=${U_VALUES:-"2 6"}
    TPERP_VALUES_TEXT=${TPERP_VALUES:-"0.5 2.0"}
    QUICK_FLAG=--quick
else
    MODE=production
    # t=1 throughout. This grid crosses from two weakly coupled layers to
    # isolated interlayer singlets for several interaction strengths.
    U_VALUES_TEXT=${U_VALUES:-"2 4 6 8"}
    TPERP_VALUES_TEXT=${TPERP_VALUES:-"0.0 0.5 1.0 1.5 2.0 2.5 3.0 4.0"}
    QUICK_FLAG=
fi

OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/sweep_data/vertical_dimer/$MODE"}
mkdir -p "$OUTPUT_DIR/archives" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/status"

IFS=' ' read -r -a U_VALUES <<< "$U_VALUES_TEXT"
IFS=' ' read -r -a TPERP_VALUES <<< "$TPERP_VALUES_TEXT"

slug() {
    printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

MANIFEST="$OUTPUT_DIR/manifest.tsv"
printf 'tag\tU\tbeta\tt\tt_perp\tarchive\n' > "$MANIFEST"

pids=()
labels=()
failures=0

run_case() {
    local tag=$1 U=$2 t_perp=$3
    local archive="$OUTPUT_DIR/archives/$tag.h5"
    local log="$OUTPUT_DIR/logs/$tag.log"
    local done_file="$OUTPUT_DIR/status/$tag.done"
    local command=("$PYTHON_BIN" "$PROGRAM")

    if [[ -n "$QUICK_FLAG" ]]; then
        command+=("$QUICK_FLAG")
    fi
    command+=(--U "$U" --beta "$BETA" --t 1.0 --t-perp "$t_perp"
              --out "$archive")

    if [[ -f "$done_file" && "$FORCE" != "1" ]]; then
        echo "skip $tag (complete)"
        return 0
    fi
    rm -f "$archive" "$done_file"
    echo "start $tag"
    {
        echo "U=$U beta=$BETA t=1 t_perp=$t_perp mode=$MODE"
        "${command[@]}"
    } > "$log" 2>&1
    touch "$done_file"
    echo "done  $tag"
}

reap_oldest() {
    local pid=${pids[0]} label=${labels[0]}
    if ! wait "$pid"; then
        echo "FAILED $label (see $OUTPUT_DIR/logs/$label.log)" >&2
        failures=$((failures + 1))
    fi
    pids=("${pids[@]:1}")
    labels=("${labels[@]:1}")
}

launch_case() {
    local tag=$1
    run_case "$@" &
    pids+=("$!")
    labels+=("$tag")
    if (( ${#pids[@]} >= MAX_JOBS )); then
        reap_oldest
    fi
}

for U in "${U_VALUES[@]}"; do
    for t_perp in "${TPERP_VALUES[@]}"; do
        tag="U$(slug "$U")_b$(slug "$BETA")_tp$(slug "$t_perp")"
        archive="$OUTPUT_DIR/archives/$tag.h5"
        printf '%s\t%s\t%s\t1.0\t%s\t%s\n' \
            "$tag" "$U" "$BETA" "$t_perp" "$archive" >> "$MANIFEST"
        launch_case "$tag" "$U" "$t_perp"
    done
done

while (( ${#pids[@]} )); do
    reap_oldest
done

if (( failures )); then
    echo "$failures sweep runs failed" >&2
    exit 1
fi
echo "sweep complete: $OUTPUT_DIR"
