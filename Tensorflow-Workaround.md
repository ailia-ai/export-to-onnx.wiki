# Reduce Transpose

You can reduce Transpose node using TransposeOptimizer caused by NCHW and NHWC mismatch.

Before:

```
graph1 = tf.Graph()
with graph1.as_default():
    tf.import_graph_def(frozen_graph_def)
    onnx_graph = tf2onnx.tfonnx.process_tf_graph(graph1, input_names=input_names, output_names=output_names, opset=10)

    model_proto = onnx_graph.make_model("onnx")
    with open("output.onnx", "wb") as f:
       f.write(model_proto.SerializeToString())
```

After:

```
graph1 = tf.Graph()
with graph1.as_default():
    tf.import_graph_def(frozen_graph_def)
    onnx_graph = tf2onnx.tfonnx.process_tf_graph(graph1, input_names=input_names, output_names=output_names, opset=10)

    from tf2onnx.optimizer.transpose_optimizer import TransposeOptimizer
    optimizer = TransposeOptimizer()
    opt_model_proto = optimizer.optimize(onnx_graph)

    model_proto = onnx_graph.make_model("onnx")
    with open("output.onnx", "wb") as f:
        f.write(model_proto.SerializeToString())
```

[tf-onnx introducing many transpose operations #15](https://github.com/onnx/tensorflow-onnx/issues/15)