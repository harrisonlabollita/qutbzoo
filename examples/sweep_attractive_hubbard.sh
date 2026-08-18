#!/usr/bin/env bash
# Temperature/doping map of the attractive Hubbard superconducting state.
#
# Production (42 runs):
#   bash examples/sweep_attractive_hubbard.sh
# Cheap workflow test (4 runs):
#   QUICK=1 bash examples/sweep_attractive_hubbard.sh
# Parallel local runs and a custom grid:
#   MAX_JOBS=4 BETAS="4 6 8 10" DENSITIES="0.7 0.8 0.9 1.0" \
#     bash examples/sweep_attractive_hubbard.sh

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
PROGRAM="$SCRIPT_DIR/attractive_hubbard_swave_dmft.py"
PYTHON_BIN=${PYTHON_BIN:-python}
MAX_JOBS=${MAX_JOBS:-1}
FORCE=${FORCE:-0}
QUICK=${QUICK:-0}

if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_JOBS must be a positive integer" >&2
    exit 2
fi

if [[ "$QUICK" == "1" ]]; then
    MODE=quick
    U_VALUES_TEXT=${U_VALUES:-"-4"}
    BETAS_TEXT=${BETAS:-"4 10"}
    DENSITIES_TEXT=${DENSITIES:-"0.7 1.0"}
    QUICK_FLAG=--quick
else
    MODE=production
    # For |U|/t=4, this crosses the normal-to-superconducting temperature
    # range and resolves the evolution from dilute filling to half filling.
    U_VALUES_TEXT=${U_VALUES:-"-4"}
    BETAS_TEXT=${BETAS:-"3 4 5 6 8 10 14"}
    DENSITIES_TEXT=${DENSITIES:-"0.5 0.6 0.7 0.8 0.9 1.0"}
    QUICK_FLAG=
fi

OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/sweep_data/attractive_hubbard/$MODE"}
mkdir -p "$OUTPUT_DIR/archives" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/status"

IFS=' ' read -r -a U_VALUES <<< "$U_VALUES_TEXT"
IFS=' ' read -r -a BETAS_ARRAY <<< "$BETAS_TEXT"
IFS=' ' read -r -a DENSITIES_ARRAY <<< "$DENSITIES_TEXT"

slug() {
    printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

MANIFEST="$OUTPUT_DIR/manifest.tsv"
printf 'tag\tU\tbeta\tdensity\tarchive\n' > "$MANIFEST"

pids=()
labels=()
failures=0

run_case() {
    local tag=$1 U=$2 beta=$3 density=$4
    local archive="$OUTPUT_DIR/archives/$tag.h5"
    local log="$OUTPUT_DIR/logs/$tag.log"
    local done_file="$OUTPUT_DIR/status/$tag.done"
    local command=("$PYTHON_BIN" "$PROGRAM")

    if [[ -n "$QUICK_FLAG" ]]; then
        command+=("$QUICK_FLAG")
    fi
    command+=(--U "$U" --beta "$beta" --density "$density"
              --delta 0.1 --mix 0.6 --out "$archive")

    if [[ -f "$done_file" && "$FORCE" != "1" ]]; then
        echo "skip $tag (complete)"
        return 0
    fi

    # An archive without its completion marker came from an interrupted run.
    rm -f "$archive" "$done_file"
    echo "start $tag"
    {
        echo "U=$U beta=$beta density=$density mode=$MODE"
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
    for beta in "${BETAS_ARRAY[@]}"; do
        for density in "${DENSITIES_ARRAY[@]}"; do
            tag="U$(slug "$U")_b$(slug "$beta")_n$(slug "$density")"
            archive="$OUTPUT_DIR/archives/$tag.h5"
            printf '%s\t%s\t%s\t%s\t%s\n' \
                "$tag" "$U" "$beta" "$density" "$archive" >> "$MANIFEST"
            launch_case "$tag" "$U" "$beta" "$density"
        done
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
