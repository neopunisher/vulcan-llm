#!/bin/bash
# Four independent copies of a small model, each its own process with its own
# KV cache and prefix cache: a testbed for cache-invalidation experiments.
# Run by vulcan-testbed.service (systemd --user); see README "Small-model testbed".
#   TESTBED_MODEL   GGUF to serve   (default: Llama 3.2 1B Q4_K_M under $VULCAN_MODELS/small)
#   TESTBED_PORTS   ports           (default: 18101 18102 18103 18104)
#   TESTBED_ARGS    extra serve args (default: -c 2048 --kv q8)
#   TESTBED_VRAM    MiB of VRAM per copy (default: an equal share of what is free at start, minus 64 MiB)
set -u
BIN=${TESTBED_BIN:-$HOME/.local/bin/vulcan-testbed}
MODEL=${TESTBED_MODEL:-${VULCAN_MODELS:-/mnt/seagate/Code/models}/small/llama-3.2-1b-instruct-q4_k_m.gguf}
read -r -a PORTS <<< "${TESTBED_PORTS:-18101 18102 18103 18104}"
read -r -a ARGS <<< "${TESTBED_ARGS:--c 2048 --kv q8}"
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/radeon_icd.json}
if [ -z "${TESTBED_VRAM:-}" ]; then
    # the GPU's own node (card0, card1, ...), not a connector like card1-DP-1
    dev=$(dirname "$(ls /sys/class/drm/card[0-9]*/device/mem_info_vram_total | head -1)")
    free=$(( ($(cat $dev/mem_info_vram_total) - $(cat $dev/mem_info_vram_used)) >> 20 ))
    TESTBED_VRAM=$(( free / ${#PORTS[@]} - 64 ))
    [ "$TESTBED_VRAM" -lt 64 ] && TESTBED_VRAM=64
fi
echo "testbed: ${#PORTS[@]} copies of $(basename "$MODEL"), ${TESTBED_VRAM} MiB VRAM each, args: ${ARGS[*]}"
pids=()
for p in "${PORTS[@]}"; do
    "$BIN" serve "$MODEL" --alias small --addr "127.0.0.1:$p" --vram-limit "$TESTBED_VRAM" "${ARGS[@]}" &
    pids+=($!)
    # let each copy see the VRAM the previous one took
    for _ in $(seq 120); do curl -sf "127.0.0.1:$p/health" >/dev/null && break; sleep 0.5; done
done
# systemctl stop: take the copies down and exit cleanly (not a failure)
trap 'kill "${pids[@]}" 2>/dev/null; wait; exit 0' TERM INT
# one copy dying takes the unit down (systemd restarts it)
wait -n
kill "${pids[@]}" 2>/dev/null
exit 1
