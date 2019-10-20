# Reduce Transpose

You can reduce Transpose node using TransposeOptimizer caused by mismatch about NCHW and NHWC.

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

# ValueError: graph_def is invalid at node u'BatchNorm/cond/AssignMovingAvg/Switch': Input 

Fixed a bug that could not freeze variable of moving_variance of BatchNormalization with convert_variables_to_constants.

```
# fix batch norm nodes
gd = sess.graph.as_graph_def()
for node in gd.node:
    if node.op == 'RefSwitch':
        node.op = 'Switch'
        for index in range(len(node.input)):
            if 'moving_' in node.input[index]:
                node.input[index] = node.input[index] + '/read'
   elif node.op == 'AssignSub':
        node.op = 'Sub'
        if 'use_locking' in node.attr: del node.attr['use_locking']

# Freeze the graph
output_node_names=["upscale/mul","hourglass/hg_2/after/hmap/conv/BiasAdd","radius/out/fc/BiasAdd"]
frozen_graph_def = tf.graph_util.convert_variables_to_constants(
    sess,
    gd,
    output_node_names
)
```

[Unable to import frozen graph with batchnorm](https://www.bountysource.com/issues/36614355-unable-to-import-frozen-graph-with-batchnorm)

# Failed to convert: inputs/outputs specified do not exist, make sure your passed

Find actual input and output name using tensorboard.

```
tensorboard --logdir=./
```

# ONNX contains if operation

Set false flag to the variable instead to placeholder.

Before

```
self.isTraining = tf.placeholder(tf.bool,name="isTrainingflag")
self.dropout_keep_prob = tf.placeholder(tf.float32, name="dropout_keep_prob")
```

After

```
self.isTraining = False
self.dropout_keep_prob = 1.0
```
