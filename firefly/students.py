"""Stage 4, small network (Student): quantized convolutional network that regresses the Teacher score.

Template (the topology of Student-S and Student-L in the paper):

    input (H, W, 1)
    4 x [ QConv2D 3x3, stride 1, no bias -> quantized ReLU -> AveragePooling 2x2 ]     filters 4w, 6w, 8w, 8w
    GlobalAveragePooling || GlobalMaxPooling -> concatenate
    QDense(16w) -> BatchNormalization -> quantized ReLU
    Dense(1) -> ReLU                                                                    one non-negative score

  * The first convolution runs at the full input resolution. A strided first convolution is cheaper in
    software but loses the fine structure that separates the classes, and it does not make the streaming
    firmware faster (the latency is set by the rate at which pixels arrive).
  * One width multiplier w sets the size: w = 1.0 is Student-S, w = 1.5 is Student-L.
  * Weights and activations are 16-bit fixed point with 6 integer bits (quantization-aware training).
  * Only the last two lines depend on the task. For classification, end with Dense(n_classes) and a
    softmax instead (not tested in this repository).

The paper's Students fold the batch normalization into the quantized dense weights during training
(QDenseBatchnorm), which needs a patched hls4ml. Here the two are separate standard layers, which the
released hls4ml converts; hls4ml applies the batch normalization as its own fixed-point layer.
"""
from qkeras import QActivation, QConv2D, QDense, quantized_bits
from tensorflow.keras.layers import (Activation, AveragePooling2D, BatchNormalization, Concatenate, Dense,
                                     GlobalAveragePooling2D, GlobalMaxPooling2D, Input)
from tensorflow.keras.initializers import Constant
from tensorflow.keras.models import Model

BITS, INT_BITS = 16, 6
BASE_FILTERS, BASE_DENSE = (4, 6, 8, 8), 16


def _width(n, w):
    return max(1, int(round(n * w)))


def _qbits():
    return quantized_bits(BITS, INT_BITS, alpha=1.0)


def build_student(input_shape=(64, 64, 1), width=1.0):
    x = inputs = Input(shape=input_shape, name="inputs_")
    for i, f in enumerate(BASE_FILTERS, 1):
        x = QConv2D(_width(f, width), (3, 3), strides=1, padding="same", use_bias=False,
                    kernel_quantizer=_qbits(), name=f"conv{i}")(x)
        x = QActivation(f"quantized_relu({BITS}, {INT_BITS})", name=f"relu{i}")(x)
        x = AveragePooling2D((2, 2), name=f"pool{i}")(x)
    x = Concatenate(name="pool_concat")([GlobalAveragePooling2D(name="gap")(x), GlobalMaxPooling2D(name="gmp")(x)])
    x = QDense(_width(BASE_DENSE, width), kernel_quantizer=_qbits(), bias_quantizer=_qbits(), name="dense1")(x)
    x = BatchNormalization(name="bn1")(x)
    x = QActivation(f"quantized_relu({BITS}, {INT_BITS})", name="relu_d1")(x)
    # Positive initial bias: with a final ReLU, an output that starts negative for every image has no
    # gradient and never recovers.
    x = Dense(1, use_bias=True, bias_initializer=Constant(1.0), name="dense2")(x)
    outputs = Activation("relu", name="outputs")(x)
    return Model(inputs, outputs, name=f"FireflyStudent_w{width}")


def load_student(cfg, input_shape=(64, 64, 1)):
    """Student with the weights selected by the distillation (best_student.h5 holds weights only)."""
    import os
    model = build_student(input_shape, cfg.student.width)
    model.load_weights(os.path.join(cfg.dir.student, "best_student.h5"))
    return model


def count_multipliers(model):
    """Number of kernel weights (k*k*Cin*Cout per convolution, Cin*Cout per dense layer). At reuse
    factor 1 the number of DSP multipliers is roughly proportional to it."""
    return int(sum(l.kernel.shape.num_elements() for l in model.layers if getattr(l, "kernel", None) is not None))
