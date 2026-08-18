#!/usr/bin/env bash
# Coupling/temperature test of the AF-to-s-wave particle-hole mapping.
#
# Production (42 paired AF/SC calculations):
#   bash examples/sweep_afm_swave_particle_hole.sh
# Cheap workflow test (4 calculations):
#   QUICK=1 bash examples/sweep_afm_swave_particle_hole.sh

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
PROGRAM="$SCRIPT_DIR/afm_swave_particle_hole.py"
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
    U_VALUES_TEXT=${U_VALUES:-"2 6"}
    BETAS_TEXT=${BETAS:-"4 10"}
    QUICK_FLAG=--quick
else
    MODE=production
    # This spans weak to strong coupling and temperatures on both sides of
    # the ordered mean-field regime. The useful plots are m_AF, 2|Phi_SC|,
    # and their mapping residual against beta for each U.
    U_VALUES_TEXT=${U_VALUES:-"2 3 4 5 6 8"}
    BETAS_TEXT=${BETAS:-"3 4 5 6 8 10 14"}
    QUICK_FLAG=
fi

OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/sweep_data/afm_swave_mapping/$MODE"}
mkdir -p "$OUTPUT_DIR/archives" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/status"

IFS=' ' read -r -a U_VALUES <<< "$U_VALUES_TEXT"
IFS=' ' read -r -a BETAS_ARRAY <<< "$BETAS_TEXT"

slug() {
    printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

MANIFEST="$OUTPUT_DIR/manifest.tsv"
printf 'tag\tU\tbeta\tarchive\n' > "$MANIFEST"

pids=()
labels=()
failures=0

run_case() {
    local tag=$1 U=$2 beta=$3
    local archive="$OUTPUT_DIR/archives/$tag.h5"
    local log="$OUTPUT_DIR/logs/$tag.log"
    local done_file="$OUTPUT_DIR/status/$tag.done"
    local command=("$PYTHON_BIN" "$PROGRAM")

    if [[ -n "$QUICK_FLAG" ]]; then
        command+=("$QUICK_FLAG")
    fi
    command+=(--U "$U" --beta "$beta" --seed 0.2 --mix 0.6 --out "$archive")

    if [[ -f "$done_file" && "$FORCE" != "1" ]]; then
        echo "skip $tag (complete)"
        return 0
    fi
    rm -f "$archive" "$done_file"
    echo "start $tag"
    {
        echo "U=$U beta=$beta mode=$MODE"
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
        tag="U$(slug "$U")_b$(slug "$beta")"
        archive="$OUTPUT_DIR/archives/$tag.h5"
        printf '%s\t%s\t%s\t%s\n' "$tag" "$U" "$beta" "$archive" >> "$MANIFEST"
        launch_case "$tag" "$U" "$beta"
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
