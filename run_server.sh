#!/usr/bin/env bash
# ==============================================================================
# DustImpact - Server / HPC Execution Launcher
#
# Single run (as before):
#   ./run_server.sh --config inputs/config_shen2023_fig6.json
#
# Batch of runs, one after another, listed in a JSON file (default: run_list.json next to this script):
#   ./run_server.sh --batch                     # uses run_list.json
#   ./run_server.sh --batch my_runs.json
#
# run_list.json:
#   {
#     "args": ["--no-checkpoint"],             optional extra arguments of main.py for every run
#     "skip_existing": true,                   optional: skip runs whose primary output file exists
#     "runs": [
#       "inputs/series/A_lab_convergence/fig6_base.json",
#       "inputs/series/C_statistics/*.json"    glob patterns are expanded (sorted)
#     ]
#   }
# A failed run does not stop the batch; each run writes its log to outputs/logs/<config name>.log and a
# summary is printed at the end (exit code 1 if any run failed).
# ==============================================================================
set -e
cd "$(dirname "$0")"

# 1. Activate virtual environment if present
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
fi

# Python interpreter (override with PYTHON=/path/to/python)
PY="${PYTHON:-python3}"

# 2. Configure headless Matplotlib and OpenMP / BLAS threading
export MPLBACKEND="Agg"
if [ -z "$OMP_NUM_THREADS" ]; then
    export OMP_NUM_THREADS=4
fi

echo "====================================================="
echo "   DUSTIMPACT SERVER RUNNER"
echo "   Python: $(command -v "$PY") ($("$PY" --version 2>&1))"
echo "   OMP_NUM_THREADS: $OMP_NUM_THREADS"
echo "   MPLBACKEND: $MPLBACKEND"
echo "====================================================="

# Adds --no-visualize unless --visualize was requested
with_visualize_default() {
    if [[ " $* " =~ " --visualize " ]]; then
        echo "$@"
    else
        echo "--no-visualize $*"
    fi
}

# 3a. Single run: execute main script with passed arguments (defaults to --no-visualize)
if [[ "$1" != "--batch" ]]; then
    if [[ " $* " =~ " --visualize " ]]; then
        "$PY" -u main.py "$@"
    else
        "$PY" -u main.py --no-visualize "$@"
    fi
    exit $?
fi

# 3b. Batch mode
shift
LIST_FILE="run_list.json"
if [[ $# -gt 0 && "$1" != --* ]]; then
    LIST_FILE="$1"
    shift
fi
if [ ! -f "$LIST_FILE" ]; then
    echo "[CHYBA] Seznam běhů '$LIST_FILE' neexistuje." >&2
    exit 2
fi

# Expand the run list (globs, skip_existing) and the common arguments with Python. Carriage returns
# (Python on Windows) are removed, otherwise the config path would not exist.
mapfile -t RUNS < <("$PY" - "$LIST_FILE" <<'PYEOF' | tr -d '\r'
import glob, json, os, sys
with open(sys.argv[1], encoding='utf-8') as f:
    spec = json.load(f)
skip = bool(spec.get('skip_existing', False))
for entry in spec.get('runs', []):
    paths = sorted(glob.glob(entry)) if any(c in entry for c in '*?[') else [entry]
    paths = [p.replace(os.sep, '/') for p in paths]
    if not paths:
        print(f'MISSING\t{entry}')
    for path in paths:
        if not os.path.isfile(path):
            print(f'MISSING\t{path}')
            continue
        if skip:
            with open(path, encoding='utf-8') as f:
                plot = json.load(f).get('plotting', {})
            fmt = plot.get('output_format', 'h5')
            out = plot.get('output_h5_filepath' if fmt == 'h5' else 'output_npz_filepath')
            if out and os.path.isfile(out):
                print(f'SKIP\t{path}\t{out}')
                continue
        print(f'RUN\t{path}')
PYEOF
)
mapfile -t LIST_ARGS < <("$PY" -c "import json,sys; [print(a) for a in json.load(open(sys.argv[1], encoding='utf-8')).get('args', [])]" "$LIST_FILE" | tr -d '\r')

mkdir -p outputs/logs
TOTAL=0; OK=0; FAILED=(); SKIPPED=0; MISSING=0
for line in "${RUNS[@]}"; do
    case "$line" in
        SKIP*)    SKIPPED=$((SKIPPED + 1)); echo "[PŘESKOČENO] ${line#SKIP	} (výstup existuje)";;
        MISSING*) MISSING=$((MISSING + 1)); echo "[CHYBÍ] ${line#MISSING	}";;
    esac
done

N_RUN=$(printf '%s\n' "${RUNS[@]}" | grep -c '^RUN' || true)
for line in "${RUNS[@]}"; do
    [[ "$line" == RUN* ]] || continue
    cfg="${line#RUN	}"
    TOTAL=$((TOTAL + 1))
    name="$(basename "$cfg" .json)"
    log="outputs/logs/${name}.log"
    echo ""
    echo "====================================================="
    echo "   BĚH $TOTAL / $N_RUN: $cfg"
    echo "   začátek: $(date '+%Y-%m-%d %H:%M:%S'), log: $log"
    echo "====================================================="
    t0=$(date +%s)
    set +e
    # shellcheck disable=SC2046
    "$PY" -u main.py --config "$cfg" $(with_visualize_default "${LIST_ARGS[@]}" "$@") 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    set -e
    dt=$(( $(date +%s) - t0 ))
    if [ "$status" -eq 0 ]; then
        OK=$((OK + 1))
        echo "   [OK] $cfg ($((dt / 3600)) h $(((dt % 3600) / 60)) min)"
    else
        FAILED+=("$cfg")
        echo "   [CHYBA] $cfg skončil s kódem $status ($((dt / 3600)) h $(((dt % 3600) / 60)) min)"
    fi
done

echo ""
echo "====================================================="
echo "   SOUHRN DÁVKY ($LIST_FILE)"
echo "   úspěšné: $OK / $TOTAL, přeskočené: $SKIPPED, chybějící konfigurace: $MISSING"
for f in "${FAILED[@]}"; do
    echo "   selhal: $f"
done
echo "====================================================="
[ ${#FAILED[@]} -eq 0 ] && [ "$MISSING" -eq 0 ]
