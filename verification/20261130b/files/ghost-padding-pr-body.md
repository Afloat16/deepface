## Tickets

Self-contained GhostFaceNet inference performance improvement.

## What has been done

The PyTorch GhostFaceNet applies `F.pad` before every SAME convolution, including 1x1 convolutions whose padding is all zero. One normal forward pass performs 74 explicit padding operations, repeatedly allocating and copying feature maps.

For odd kernels with stride one, TensorFlow SAME padding is symmetric for every input size. Pass that padding to `nn.Conv2d` itself and omit the separate padding operation. This also removes the zero-padding copies before 1x1 convolutions. The existing explicit calculation remains for strided and even-kernel convolutions; `pad_same=False` keeps its unpadded behavior.

The official checkpoint still loads unchanged. Parameter names, tensor shapes, predictions, and the public API are preserved.

## How to test

Base: `8cec026045be164e14b510c55c1264e743dc4999`.

```sh
DEEPFACE_BACKEND_ENGINE=pytorch python -m pytest -q tests/unit/test_ghostfacenet_padding.py
make lint
```

- **44 passed** on Python 3.12.14 / Torch 2.6.0+cpu. These compare against explicit TensorFlow-style SAME padding for odd/even kernels, strides 1/2, rectangular inputs, standard/depthwise convolutions, optional activations, and disabled padding. Training checks cover input and parameter gradients plus BatchNorm state.
- These compatibility controls also pass on the baseline; the improvement concerns inference work and allocation, not a baseline output failure.
- Pylint 2.15.10: **10.00/10** for the complete `deepface/` tree on Python 3.10.22, matching the CI Python minor version.
- MyPy 1.14.1: **145 source files passed** on Python 3.10.22.
- New-test Black formatting and `git diff --check` pass.
- The pretrained client and public `DeepFace.represent()` were exercised in five fresh baseline/candidate process pairs. Every returned embedding and public result field is exactly identical, and input arrays remain unchanged.

The original full unit suite, other recognition models, CUDA, and ONNX export were not run for this focused change.

## Pretrained public-call measurements

The probe loads the released `ghostfacenet_v1.pth` checkpoint and uses the project's `tests/unit/dataset/img1.jpg` through `img8.jpg`, resized to 112x112 BGR inputs. The checkpoint SHA-256 is `2cf25bf022145a9b7682c7b337f07b27356b6cd6b68cb54a487912600131d04b`.

The timed paths are the pretrained client's `forward()` and the full public call:

```python
DeepFace.represent(
    images,
    model_name="GhostFaceNet",
    detector_backend="skip",
)
```

Model loading and image-file decoding are outside the measured interval. The public call includes its normal image preprocessing, batch construction, model inference, and result assembly.

Environment: Linux x86-64, Python 3.12.14, Torch 2.6.0+cpu, NumPy 1.26.4, OpenCV 4.11.0. Each process is pinned to CPU 8, with one Torch intra-op and one inter-op thread. Each case uses two warmups and seven measured calls. The table reports the median of per-process medians over five fresh baseline/candidate pairs, alternating their order. Wall-clock and thread CPU times were both recorded.

Wall-clock medians, in milliseconds:

| Call | Images | Base | Change |
| --- | ---: | ---: | ---: |
| Pretrained client forward | 1 | 27.493 | 23.203 |
| Public represent | 1 | 28.243 | 23.290 |
| Pretrained client forward | 8 | 199.294 | 167.262 |
| Public represent | 8 | 197.421 | 167.960 |

The public-call latency decreases by about **17.5%** for one image and **14.9%** for eight images in this setup.

A separate CPU profiler pass over the same pretrained forward call reports:

| Padding work | Base | Change |
| --- | ---: | ---: |
| Explicit `aten::constant_pad_nd` calls | 74 | 8 |
| Cumulative padding allocation, one image | 27,535,664 bytes | 8,415,952 bytes |
| Cumulative padding allocation, eight images | 220,285,312 bytes | 67,327,616 bytes |

The roughly **69.4%** reduction is in cumulative allocation attributed to explicit padding, not total allocation or peak resident memory. The benefit is specific to this PyTorch GhostFaceNet path; GPU latency and other models are not inferred from these CPU measurements.
