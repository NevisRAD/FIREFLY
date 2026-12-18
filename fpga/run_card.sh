#!/bin/bash
# Run a built kernel on the card and compare its outputs with the C simulation.
# NOT exercised by the toy example: it needs the card, XRT and a built .xclbin (fpga/build.sh).
#
# Usage: fpga/run_card.sh <project dir> [n_images]
#   n_images  use only the first n images of tb_data/tb_input_features.dat (default: all).
#             The host checks that input and reference have the same number of lines.
# Inputs in <project dir>/tb_data (written by hls4ml when test vectors are passed to the conversion):
#   tb_input_features.dat      one image per line
#   tb_output_predictions.dat  reference outputs, one per line (use the C-simulation outputs)
set -uo pipefail
PROJECT=$(realpath "${1:?usage: run_card.sh <project dir> [n_images]}")
N=${2:-0}
source "${VITIS_SETTINGS:-/tools/Xilinx/Vitis/2023.1/settings64.sh}" > /dev/null 2>&1
source "${XRT_SETUP:-/opt/xilinx/xrt/setup.sh}" > /dev/null 2>&1
export LD_LIBRARY_PATH=$XILINX_VIVADO/tps/lnx64/gcc-9.3.0/lib64:${LD_LIBRARY_PATH:-}

RUN=$(mktemp -d); mkdir -p "$RUN/tb_data"; cd "$RUN"
if [ "$N" -gt 0 ]; then
    head -n "$N" "$PROJECT/tb_data/tb_input_features.dat" > tb_data/in.dat
    head -n "$N" "$PROJECT/tb_data/tb_output_predictions.dat" > tb_data/tb_output_predictions.dat
else
    cp "$PROJECT/tb_data/tb_input_features.dat" tb_data/in.dat
    cp "$PROJECT/tb_data/tb_output_predictions.dat" tb_data/tb_output_predictions.dat
fi
timeout 900 "$PROJECT/host" -x "$PROJECT/build_hw_rel/kernel_wrapper.xclbin" -i tb_data/in.dat -o tb_data/hw.dat
echo "host exit code $?"

# The host's own mismatch count is unreliable (it parses the reference into the input type, so
# references >= 2 wrap). Compare the files directly instead.
paste tb_data/hw.dat tb_data/tb_output_predictions.dat | awk '{d=$1-$2; if(d<0)d=-d; if(d>m)m=d; if(d>0.01)k++}
    END{print "n=" NR, "max|card - csim|=" m, "n(>0.01)=" k+0}'
echo "outputs in $RUN/tb_data/hw.dat"
