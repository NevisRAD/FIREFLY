"""Stage 5: convert the Student to an HLS project with hls4ml and check it with the bit-accurate
C simulation. See docs/05_firmware.md.

Usage:  python scripts/04_convert_hls.py [--config config.yaml] [--quick]
Reads   <out>/student/best_student.h5, <out>/data/X_*.npy
Writes  <out>/hls/project/            the HLS project (firmware/, build scripts, tb_data/ test vectors)
        <out>/hls/hls4ml_config.json  the configuration that was used
        <out>/hls/precisions.json     result type of every layer after hls4ml's precision inference
        <out>/hls/csim.npz            keras_<kind>, hls_<kind>: outputs on the first n_csim images of each evaluation set
        <out>/hls/agreement.json      C simulation vs QKeras, per evaluation set and combined
"""
import _common  # noqa: F401
import json
import os

import numpy as np

from firefly import config, distill, hls, students, toy_data


def main():
    cfg = config.from_args(__doc__.splitlines()[0])
    h = cfg.hls
    X0, _ = toy_data.load_split(cfg, "test")
    model = students.load_student(cfg, X0.shape[1:])
    print(f"Student: {model.count_params():,} parameters, {students.count_multipliers(model):,} multipliers")

    hls_config = hls.make_config(model, h.reuse, h.backend, h.wide_results)
    json.dump(hls_config, open(os.path.join(cfg.dir.hls, "hls4ml_config.json"), "w"), indent=1)
    for name, lc in hls_config["LayerName"].items():
        if "Strategy" in lc:
            print(f"  {name:8s} reuse factor {lc['ReuseFactor']}  {lc['Strategy']}")

    hls_model = hls.convert(model, hls_config, os.path.join(cfg.dir.hls, "project"), h.backend, h.part, h.board)
    hls_model.compile()
    json.dump(hls.layer_precisions(hls_model), open(os.path.join(cfg.dir.hls, "precisions.json"), "w"), indent=1)

    arrays, report, images = {}, {}, []
    for kind, split in toy_data.EVAL_SETS.items():
        X = toy_data.load_split(cfg, split)[0][:h.n_csim]
        images.append(X)
        arrays[f"keras_{kind}"] = distill.predict(model, X)
        arrays[f"hls_{kind}"] = hls.csim(hls_model, X)
        report[kind] = hls.agreement(arrays[f"hls_{kind}"], arrays[f"keras_{kind}"])
    yk = np.concatenate([arrays[f"keras_{k}"] for k in toy_data.EVAL_SETS])
    yh = np.concatenate([arrays[f"hls_{k}"] for k in toy_data.EVAL_SETS])
    report["all"] = hls.agreement(yh, yk)
    np.savez(os.path.join(cfg.dir.hls, "csim.npz"), **arrays)
    # Test vectors for a later run on hardware: the same images (background, shower, vertex, in this
    # order), one per line, and the C-simulation outputs as reference.
    tb = os.path.join(cfg.dir.hls, "project", "tb_data")
    os.makedirs(tb, exist_ok=True)
    np.savetxt(os.path.join(tb, "tb_input_features.dat"), np.concatenate(images).reshape(len(yh), -1), fmt="%.6g")
    np.savetxt(os.path.join(tb, "tb_output_predictions.dat"), yh, fmt="%.8g")
    json.dump(report, open(os.path.join(cfg.dir.hls, "agreement.json"), "w"), indent=1)

    # Check: the firmware must reproduce the software Student.
    for kind, r in report.items():
        print(f"  {kind:10s} n {r['n']:5d}  max |HLS - QKeras| {r['max_abs']:.5f}  mean difference {r['mean_diff']:+.5f}  "
              f"(spread of the Student output {r['keras_std']:.3f})")
    print(f"wrote {cfg.dir.hls}")


if __name__ == "__main__":
    main()
