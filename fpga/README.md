# From the HLS project to a running FPGA kernel

**Status: none of the commands on this page were run for the toy model.** They are the steps that
produced the results in the paper for an Alveo U250, with the paths made generic. The paper's own
scripts and configurations are in
[E2E4RAD `ubOpenV2/notebook/fpga_cost/`](https://github.com/seokjuchung/E2E4RAD/tree/main/ubOpenV2/notebook/fpga_cost).
One step was checked for the toy Student: generating the Alveo project in step 1 (see there).

## Requirements

| What | Version used for the paper |
|---|---|
| Vitis and Vitis HLS | 2023.1 |
| XRT | the release matching the card shell |
| Card and platform | Alveo U250, `xilinx_u250_gen3x16_xdma_4_1_202210_1` |
| hls4ml | [NevisRAD/hls4ml](https://github.com/NevisRAD/hls4ml), branch `firefly` (v1.2.0 plus the `VitisAccelerator` backend) |

The released hls4ml used by the example has the `Vitis` backend, which writes the network as a
Vitis HLS project. Running on an Alveo card also needs a kernel wrapper, a card configuration and
a host application. The `VitisAccelerator` backend of the fork writes these.

As of 2026-12-18 the `firefly` branch on GitHub needs one more fix for `io_stream` projects, in
`hls4ml/writer/vitis_accelerator_writer.py` (the input dimensions are read with
`dims = [str(d) for d in inp.shape]`). Without it, writing the project fails.

## Steps

### 1. Generate the Alveo project

Install the fork in place of the released hls4ml, load the Vitis environment (the backend looks up
the installed platforms), set `backend: VitisAccelerator` in `config.yaml`, and rerun stage 5:

    pip install --no-deps git+https://github.com/NevisRAD/hls4ml@firefly
    source <Vitis>/2023.1/settings64.sh
    python scripts/04_convert_hls.py

Checked for the toy Student on our FPGA server, where the fork is installed from a checkout that
includes the fix above: the project is written and the C simulation agrees with QKeras as in
[docs/05_firmware.md](../docs/05_firmware.md). In addition to the files of the
`Vitis` backend, `output/hls/project/` then contains:

    Makefile                 targets: hls (C synthesis), xclbin (link), host, all
    accelerator_card.cfg     platform, kernel clock for HLS, memory bank and SLR of the kernel
    hls_config.tcl           extra Vitis HLS settings (pre_tcl)
    kernel_wrapper.cpp/.h    reads a batch of images from memory, calls the network, writes the scores
    myproject_host_cl.cpp    host application (OpenCL), with libs/

### 2. Edit the project settings

- `hls_config.tcl`: add

      config_dataflow -scalar_fifo_depth 32 -start_fifo_depth 32

  Without it the kernel wrapper deadlocks when it processes more than a few images per call. The
  C simulation and a three-image co-simulation do not show the problem. `fpga/build.sh` adds the
  line if it is missing.
- `accelerator_card.cfg`: check `platform`, and that there is one kernel (`nk=kernel_wrapper:1`)
  placed in one super logic region (`slr=kernel_wrapper_1:SLR0`) with input and output on one
  memory bank (`sp=kernel_wrapper_1.in:DDR[0]`, `sp=kernel_wrapper_1.out:DDR[0]`). `clock` under
  `[hls]` is the HLS target clock (200 MHz, 5 ns).

### 3. C synthesis

    VITIS_SETTINGS=<Vitis>/2023.1/settings64.sh XRT_SETUP=/opt/xilinx/xrt/setup.sh \
        fpga/build.sh output/hls/project hls

This can take from tens of minutes to hours. Read the latency and initiation interval (in clock
cycles) and the resource estimates from the Vitis HLS synthesis report in the build directory. HLS estimates of look-up tables,
flip-flops and block RAM are conservative; for the paper's Students they were 1.4 to 2.5 times the
values after place and route, while the DSP estimate was accurate.

### 4. Link and build the host

    fpga/build.sh output/hls/project all

This takes hours. It produces `build_hw_rel/kernel_wrapper.xclbin` and `host`. Check in the log that timing
closed at the kernel clock, and take the resource utilization after implementation from the
reports. Compare it with **one super logic region**, a quarter of the U250, if several kernels are
to run side by side.

### 5. Run on the card

    xbutil examine                      # the shell must be the one the kernel was linked for
    fpga/run_card.sh output/hls/project 64     # first 64 images
    fpga/run_card.sh output/hls/project        # all test vectors

`tb_data/tb_input_features.dat` and `tb_output_predictions.dat` are written by stage 5: the images
that went through the C simulation and its outputs. The script prints the largest difference
between card and C simulation. For the paper's Students it was below 4 × 10⁻⁴.

### 6. Throughput and power

    fpga/profile_card.sh output/hls/project 50 <card BDF>

The host loops over the images held in memory, so file reading is excluded. End-to-end time per
image is the wall-clock time divided by the number of images; kernel-only latency is the HLS cycle
count times the clock period.

## Pitfalls

- **"failed to load xclbin: Invalid argument".** The card has only its base shell, for example
  after a reboot. Reload the user partition (`xbmgmt program --shell ...`, needs root).
- **The kernel hangs after "Starting FPGA run".** The dataflow FIFO line of step 2 is missing.
- **The host reports thousands of mismatches.** It parses the reference file into the *input*
  type, so every reference value of 2 or more wraps around. Compare the output file with the C
  simulation yourself, as `fpga/run_card.sh` does.
- **A reuse factor on an early layer lengthens the initiation interval.** In our tests, reuse
  factor 8 on the second convolution (32×32 pixels) raised the interval from about 13,000 to
  18,500 cycles; reuse factor 4 did not.
- **Rounding on the first convolution can break its pipelining.** In the paper's configuration the
  first convolution keeps a truncating result type for this reason, while later layers round.
