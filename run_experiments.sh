#!/usr/bin/env bash
# Benchmark all five algorithms in one session, then plot the comparisons.
#
# Usage:   ./run_experiments.sh            (from WSL, in the repository root)
# Options: TRIALS=20 WARMUPS=5 LAUNCH="uv run torchrun" ./run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"

LAUNCH=${LAUNCH:-uv run torchrun}
PYTHON=${PYTHON:-uv run python}
WARMUPS=${WARMUPS:-5}
TRIALS=${TRIALS:-20}
MESSAGE_RANKS=8
RANK_COUNTS=(2 4 8 16)
RANK_COUNT_SIZE=1MiB
ALLGATHER_SIZES=(1KiB 4KiB 16KiB 64KiB 256KiB 1MiB 4MiB 8MiB)  # per rank
BROADCAST_SIZES=(1KiB 4KiB 16KiB 64KiB 256KiB 1MiB 4MiB 16MiB 64MiB)  # root message

declare -A FOLDERS=(
    [ring]=ring_allgather
    [recursive]=recursive_doubling_allgather
    [swing]=swing_allgather
    [binary_tree]=binary_tree_broadcast
    [binomial]=binomial_tree_broadcast
)

benchmark() {  # benchmark <ranks> <algorithm> <experiment> [extra options...]
    $LAUNCH --standalone --nproc-per-node="$1" main.py --benchmark "$2" \
        --experiment "$3" --warmups "$WARMUPS" --trials "$TRIALS" "${@:4}"
}

for algorithm in ring recursive swing binary_tree binomial; do
    case $algorithm in
        ring | recursive | swing) sizes=("${ALLGATHER_SIZES[@]}") ;;
        *) sizes=("${BROADCAST_SIZES[@]}") ;;
    esac
    echo "== $algorithm: message size (${MESSAGE_RANKS} ranks)"
    benchmark "$MESSAGE_RANKS" "$algorithm" message_size --sizes "${sizes[@]}"

    # One CSV per algorithm for all rank counts, so plots pick it up as one experiment.
    stamp=$(date -u +%Y-%m-%d_%H-%M-%S_%6N_UTC)
    csv="results/${FOLDERS[$algorithm]}/rank_count/$stamp/measurements.csv"
    for ranks in "${RANK_COUNTS[@]}"; do
        echo "== $algorithm: rank count ($ranks ranks, $RANK_COUNT_SIZE)"
        benchmark "$ranks" "$algorithm" rank_count --sizes "$RANK_COUNT_SIZE" --output "$csv"
    done
done

$PYTHON main.py --plot all
$PYTHON main.py --plot all --collective broadcast
echo "Done. Comparison plots are under results/plots/."
