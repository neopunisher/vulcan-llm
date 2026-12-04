#!/bin/bash
# Golden-logits regression check (see "Golden logits" in README.md).
#
#   scripts/golden.sh                 check every model with a file in tests/golden/
#   scripts/golden.sh --write         rewrite those files from this checkout
#   scripts/golden.sh --write MODEL.. write (or add) goldens for these GGUF file names
#   scripts/golden.sh MODEL..         check only these (file stems or GGUF names)
#
# One PASS/FAIL line per model; exits non-zero if any model fails or is
# missing. Needs the GPU to itself: run it inside the GPU lock. Extra
# arguments to vulcan (e.g. --tol 0.05) go in $GOLDEN_ARGS; $VULCAN_BIN
# checks another binary instead of building this checkout's.
set -u
cd "$(dirname "$0")/.."
MODELS_DIR=${VULCAN_MODELS:-/mnt/seagate/Code/models}
DIR=tests/golden
BIN=${VULCAN_BIN:-target/release/vulcan}

write=0
if [ "${1:-}" = --write ]; then
    write=1
    shift
fi

if [ -z "${VULCAN_BIN:-}" ]; then
    cargo build --release --quiet || exit 1
fi

# model file stems: the arguments, or every golden on record
stems=()
for a in "$@"; do
    a=$(basename "$a")
    stems+=("${a%.gguf}")
done
if [ ${#stems[@]} = 0 ]; then
    for f in "$DIR"/*.json; do
        [ -e "$f" ] || continue
        f=$(basename "$f")
        stems+=("${f%.json}")
    done
fi
[ ${#stems[@]} -gt 0 ] || { echo "no goldens in $DIR" >&2; exit 1; }

source="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src shaders build.rs || echo -dirty)"
fails=0
for stem in "${stems[@]}"; do
    gguf=$(find "$MODELS_DIR" -maxdepth 2 -name "$stem.gguf" | head -n 1)
    if [ -z "$gguf" ]; then
        echo "FAIL $stem: model file $stem.gguf not found under $MODELS_DIR"
        fails=$((fails + 1))
        continue
    fi
    if [ $write = 1 ]; then
        "$BIN" golden "$gguf" --write "$DIR/$stem.json" --source "$source" ${GOLDEN_ARGS:-} 2>/dev/null \
            || { echo "FAIL $stem: write failed"; fails=$((fails + 1)); }
    else
        log=$(mktemp)
        out=$("$BIN" golden "$gguf" --check "$DIR/$stem.json" ${GOLDEN_ARGS:-} 2>"$log")
        status=$?
        if [ -n "$out" ]; then echo "$out"; else echo "FAIL $stem: $(tail -n 1 "$log")"; fi
        if [ $status != 0 ]; then
            grep '^  ' "$log"
            fails=$((fails + 1))
        fi
        rm -f "$log"
    fi
done
[ $fails = 0 ] || { echo "$fails of ${#stems[@]} failed"; exit 1; }
