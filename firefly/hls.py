"""Stage 5, firmware generation: hls4ml configuration, conversion and bit-accurate C simulation.

The configuration has two parts.
  Precision     hls4ml takes the weight and activation precisions from the QKeras quantizers and infers
                the widths of the convolution and dense results ("auto"). Set by hand: the input type, and
                wider, rounding types for the pooling results and the output (see POOL_PRECISION), and
                the types of the floating-point parameters (batch normalization, final Dense).
  Reuse factor  the number of multiplications that share one multiplier. The first convolution sees every
                input pixel and must keep pace with the input stream, so it uses reuse factor 1 (Latency
                strategy). Later layers see at most a quarter (conv2) or a sixteenth of the pixels and can
                share multipliers (Resource strategy). Raising the reuse factor of a layer that still runs
                at a high pixel rate makes that layer the bottleneck and lengthens the initiation interval.
"""
import contextlib
import os

import numpy as np

# Layers that keep reuse factor 1 / Latency, and reuse factors of the other kernel layers, per scheme.
REUSE = {
    "rf1": dict(latency=None, special={}, default=1),                       # no sharing anywhere
    "mix8c2": dict(latency=("conv1", "conv2"), special={}, default=8),      # Student-S in the paper
    "mix8c2r4": dict(latency=("conv1",), special={"conv2": 4}, default=8),  # Student-L in the paper
}
INPUT_PRECISION = "ufixed<16,1>"   # images are normalized to [0, 1]
# Results that hls4ml would otherwise give the 16-bit type of the preceding activation. An average of
# 4 (or more) values needs extra fractional bits; without them every pooling truncates and the output
# is biased low.
POOL_PRECISION = "ufixed<22,6,RND,SAT>"
POOL_ACCUM = "ufixed<32,14>"       # holds the sum over the pooling window (global pooling: the whole feature map)
OUTPUT_PRECISION = "fixed<26,10,RND,SAT>"


@contextlib.contextmanager
def keras2_parser():
    """Route hls4ml to its Keras 2 parser.

    hls4ml (1.3) chooses the parser from the version of the installed `keras` package. With TensorFlow
    2.16 or later that package is Keras 3, while QKeras models are Keras 2 (tf-keras) models, and the
    Keras 3 parser fails on them ("'Node' object has no attribute 'arguments'"). Inside this context
    `keras.__version__` reports the tf-keras version, which selects the Keras 2 parser.
    """
    try:
        import keras
        import tf_keras
    except ImportError:          # Keras 2 only installation: nothing to do
        yield
        return
    saved = keras.__version__
    keras.__version__ = tf_keras.__version__
    try:
        yield
    finally:
        keras.__version__ = saved


def fit_precision(values, bits=16):
    """Signed fixed-point type of `bits` bits whose integer part just covers the largest |value|."""
    m = float(np.abs(values).max())
    integer = max(1, int(np.floor(np.log2(m))) + 2) if m > 0 else 1    # sign bit included
    return f"fixed<{bits},{integer}>"


def make_config(model, reuse="mix8c2", backend="Vitis", wide=True):
    """hls4ml configuration with one entry per layer. wide=False leaves every result type to hls4ml."""
    import hls4ml
    scheme = REUSE[reuse]
    with keras2_parser():
        cfg = hls4ml.utils.config_from_keras_model(model, granularity="name", backend=backend)
    cfg["Model"]["Strategy"] = "Latency"
    cfg["Model"]["ReuseFactor"] = 1
    layers = cfg["LayerName"]
    layers[model.layers[0].name]["Precision"]["result"] = INPUT_PRECISION
    if wide:
        for layer in model.layers:
            if "Pooling" in type(layer).__name__:
                layers[layer.name]["Precision"].update(result=POOL_PRECISION, accum=POOL_ACCUM)
        layers[model.layers[-1].name]["Precision"]["result"] = OUTPUT_PRECISION
        # Layers without a QKeras quantizer (batch normalization, the final Dense) hold floating-point
        # parameters. Give them 16 bits with only as many integer bits as their values need.
        for layer in model.layers:
            kind = type(layer).__name__
            if kind == "BatchNormalization":
                gamma, beta, mean, var = layer.get_weights()
                scale = gamma / np.sqrt(var + layer.epsilon)
                layers[layer.name]["Precision"].update(scale=fit_precision(scale), bias=fit_precision(beta - mean * scale))
            elif kind == "Dense":
                w, b = layer.get_weights()
                layers[layer.name]["Precision"].update(weight=fit_precision(w), bias=fit_precision(b))
    for layer in model.layers:
        if getattr(layer, "kernel", None) is None:
            continue                                   # only convolution and dense layers have multipliers
        if scheme["latency"] is None or layer.name in scheme["latency"]:
            rf = 1
        else:
            rf = scheme["special"].get(layer.name, scheme["default"])
        layers[layer.name]["ReuseFactor"] = rf
        layers[layer.name]["Strategy"] = "Latency" if rf == 1 else "Resource"
    return cfg


def convert(model, hls_config, output_dir, backend="Vitis", part="xcu250-figd2104-2L-e", board=None):
    """Write the HLS project to output_dir and return the hls4ml model. io_stream: the image is read pixel by pixel."""
    import hls4ml
    kwargs = dict(hls_config=hls_config, backend=backend, output_dir=output_dir, part=part, io_type="io_stream")
    if board and backend.lower() == "vitisaccelerator":
        kwargs["board"] = board
    with keras2_parser():
        return hls4ml.converters.convert_from_keras_model(model, **kwargs)


def csim(hls_model, X):
    """Bit-accurate C simulation of the firmware (compiled with g++, no Xilinx tools needed)."""
    return np.asarray(hls_model.predict(np.ascontiguousarray(X, dtype=np.float32))).ravel().astype(np.float32)


def agreement(y_hls, y_keras):
    """Difference between the C simulation and the QKeras model on the same images."""
    d = y_hls - y_keras
    return dict(n=int(len(d)), max_abs=float(np.abs(d).max()), mean_abs=float(np.abs(d).mean()),
                mean_diff=float(d.mean()), keras_std=float(y_keras.std()),
                pearson=float(np.corrcoef(y_hls, y_keras)[0, 1]))


def layer_precisions(hls_model):
    """Result type of every layer after hls4ml's precision inference, for the record."""
    out = {}
    for layer in hls_model.get_layers():
        try:
            out[layer.name] = str(layer.get_output_variable().type.precision)
        except Exception:
            pass
    return out
