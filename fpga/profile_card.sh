#!/bin/bash
# Throughput and board power while the host loops over the input in memory.
# NOT exercised by the toy example: it needs the card, XRT and a built .xclbin.
#
# Usage: fpga/profile_card.sh <project dir> <repeats> <card BDF, e.g. 0000:5e:00.1>
set -uo pipefail
PROJECT=$(realpath "${1:?usage: profile_card.sh <project dir> <repeats> <card BDF>}")
REPEATS=${2:-20}
BDF=${3:?card BDF (see xbutil examine)}
LOG=$PROJECT/power.log
source "${VITIS_SETTINGS:-/tools/Xilinx/Vitis/2023.1/settings64.sh}" > /dev/null 2>&1
source "${XRT_SETUP:-/opt/xilinx/xrt/setup.sh}" > /dev/null 2>&1
export LD_LIBRARY_PATH=$XILINX_VIVADO/tps/lnx64/gcc-9.3.0/lib64:${LD_LIBRARY_PATH:-}
power() { xbutil examine --report electrical --device "$BDF" 2>/dev/null | awk '/^ *Power *:/{print $3}'; }

: > "$LOG"
for _ in $(seq 20); do echo "idle $(date +%s.%N) $(power)" >> "$LOG"; sleep 0.5; done
( while true; do echo "run $(date +%s.%N) $(power)" >> "$LOG"; sleep 0.5; done ) & POLL=$!
cd "$PROJECT"
timeout 1200 ./host -x ./build_hw_rel/kernel_wrapper.xclbin -i tb_data/tb_input_features.dat -o /tmp/profile_out.dat -r "$REPEATS" 2>&1 \
    | tee host_profile.log | grep -E "throughput|Processed|samples in"
kill $POLL; wait $POLL 2>/dev/null
awk '$1=="idle"&&$3!=""{i+=$3;ni++} $1=="run"&&$3!=""{r+=$3;nr++}
     END{printf "board power: idle %.2f W (n=%d), during the run %.2f W (n=%d)\n", i/ni, ni, r/nr, nr}' "$LOG"
