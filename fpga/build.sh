#!/bin/bash
# Synthesize and link an hls4ml VitisAccelerator project for an Alveo card, and build the host application.
# NOT exercised by the toy example: it needs Vitis 2023.1, XRT and the card's platform files.
#
# Usage: fpga/build.sh <project dir> [hls|all]
#   hls   Vitis HLS C synthesis only (kernel .xo and synthesis reports; tens of minutes)
#   all   C synthesis, v++ link to an .xclbin, host application (hours)
# Environment: VITIS_SETTINGS (default /tools/Xilinx/Vitis/2023.1/settings64.sh)
#              XRT_SETUP      (default /opt/xilinx/xrt/setup.sh)
set -uo pipefail
PROJECT=${1:?usage: build.sh <project dir> [hls|all]}
TARGET=${2:-all}
source "${VITIS_SETTINGS:-/tools/Xilinx/Vitis/2023.1/settings64.sh}" > /dev/null 2>&1
source "${XRT_SETUP:-/opt/xilinx/xrt/setup.sh}" > /dev/null 2>&1
cd "$PROJECT" || exit 1

# The kernel wrapper deadlocks on batches of more than a few images unless the dataflow FIFOs are deepened.
grep -q "scalar_fifo_depth" hls_config.tcl || \
    echo "config_dataflow -scalar_fifo_depth 32 -start_fifo_depth 32" >> hls_config.tcl

LOG=build_${TARGET}.log
echo "START $(date)" > "$LOG"
/usr/bin/time -v make "$TARGET" TARGET=hw >> "$LOG" 2>&1
RC=$?
echo "EXIT $RC END $(date)" >> "$LOG"
tail -n 3 "$LOG"
exit $RC
