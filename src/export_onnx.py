import time

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

from src.crnn import build_crnn
from src.unet import build_unet


def export_model(model, input_spec, out_path):
    @tf.function(input_signature=[input_spec])
    def fn(x):
        return model(x, training=False)

    tf2onnx.convert.from_function(
        fn, input_signature=[input_spec], opset=15, output_path=out_path
    )
    print("Exported:", out_path)


def benchmark(name, tf_model, onnx_path, sample):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Warmup
    tf_out = tf_model(sample, training=False).numpy()
    ort_out = sess.run(None, {in_name: sample})[0]
    diff = float(np.max(np.abs(tf_out - ort_out)))

    t0 = time.time()
    for _ in range(10):
        tf_model(sample, training=False).numpy()
    tf_ms = (time.time() - t0) / 10 * 1000

    t0 = time.time()
    for _ in range(10):
        sess.run(None, {in_name: sample})
    ort_ms = (time.time() - t0) / 10 * 1000

    print(f"{name:6s} | max diff {diff:.2e} | TF {tf_ms:6.1f} ms | ONNX {ort_ms:6.1f} ms | speedup {tf_ms / ort_ms:.2f}x")


if __name__ == "__main__":
    unet = build_unet()
    unet.load_weights("models/unet_resumes_scan.weights.h5")
    export_model(
        unet,
        tf.TensorSpec((1, 320, 240, 1), tf.float32, name="page"),
        "models/unet_resumes_scan.onnx",
    )

    crnn = build_crnn(32, 480)
    crnn.load_weights("models/crnn_v6_scan.weights.h5")
    export_model(
        crnn,
        tf.TensorSpec((None, 32, 480, 1), tf.float32, name="lines"),
        "models/crnn_v6_scan.onnx",
    )

    page_sample = np.random.rand(1, 320, 240, 1).astype(np.float32)
    lines_sample = np.random.rand(20, 32, 480, 1).astype(np.float32)
    benchmark("U-Net", unet, "models/unet_resumes_scan.onnx", page_sample)
    benchmark("CRNN", crnn, "models/crnn_v6_scan.onnx", lines_sample)