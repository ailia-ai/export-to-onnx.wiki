# RuntimeError: Only tuples, lists and Variables supported as JIT inputs, but got collections.OrderedDict

Please replace OrderedDict to tuple.

Before:

```
result = OrderedDict()
x = features["out"]
x = self.classifier(x)
x = F.interpolate(x, size=input_shape, mode='bilinear')
result["out"] = x
return result
```

After:

```
x = features["out"]
x = self.classifier(x)
x = F.interpolate(x, size=input_shape, mode='bilinear')
return x
```

[RuntimeError: Only tuples, lists and Variables supported as JIT inputs, but got dict #13040](https://github.com/pytorch/pytorch/issues/13040)

# KeyError: 'upsample_bilinear2d'

Currently torch.onnx could not export interpolate with "bilinear". Please replace "bilinear" to "nearest", or add these lines to /usr/local/lib/python3.7/site-packages/torch/onnx/symbolic_opset10.py.

```
upsample_bilinear1d = _interpolate('upsample_bilinear1d', 3, "linear")
upsample_bilinear2d = _interpolate('upsample_bilinear2d', 4, "linear")
upsample_bilinear3d = _interpolate('upsample_bilinear3d', 5, "linear")
```

[upsample_bilinear2d issue when exporting to onnx #22906](https://github.com/pytorch/pytorch/issues/22906)

# object has no attribute ‘track_running_stats’

Please set track_running_stats to BatchNorm2d and InstanceNorm2d.

```
def recursion_change_bn(module):
    if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.InstanceNorm2d):
        module.track_running_stats = 1
    else:
        for i, (name, module1) in enumerate(module._modules.items()):
            module1 = recursion_change_bn(module1)
    return module

for i, (name, module) in enumerate(model._modules.items()):
    module = recursion_change_bn(model)
model.eval()
```
[‘BatchNorm2d’ object has no attribute ‘track_running_stats’](https://discuss.pytorch.org/t/batchnorm2d-object-has-no-attribute-track-running-stats/17525)