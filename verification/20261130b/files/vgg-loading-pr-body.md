## Tickets

Self-contained, measured improvement to PyTorch VGG-Face initialization.

### What has been done

The VGG-Face factory allocates and randomly initializes 145,002,878 float32 parameters, then loads a second full set from its checkpoint and copies those values over the initialized parameters. The first set of random values is never used for inference.

Build the pretrained model structure on the meta device and assign the checkpoint tensors when loading it. The shared loader retains its existing copy behavior by default. Its explicit assignment option preserves the model's expected dtypes, checkpoint version metadata, strict validation, and legacy BatchNorm counter defaults.

The normal `base_model()` constructor is unchanged. All 580,011,512 bytes of model state, including the classifier, remain present with identical values and layouts. This is separate from #1771, which releases the unused classifier after loading. No classifier removal is included here.

### Measured behavior

Base: `8cec026045be164e14b510c55c1264e743dc4999`. Linux x86-64, Python 3.12.14, PyTorch 2.6.0+cpu, NumPy 1.26.4, OpenCV 4.11.0.

Five fresh baseline/candidate process pairs, alternating order, pinned to CPU 8 with one Torch intra-op and inter-op thread. Imports, image decoding, and a streaming checkpoint hash occur before timing. The official checkpoint is already cached; its hash read also warms the filesystem cache. Each process calls `DeepFace.build_model("VGG-Face")` once, then `DeepFace.represent(..., detector_backend="skip")` for batches of one and four, followed by a two-image `DeepFace.verify` call. Inputs are the first four repository dataset images resized to 224 x 224 BGR.

Medians across the five processes per version:

| Measurement | Base | Change |
| --- | ---: | ---: |
| Model-loading wall time | 1,845.671 ms | 970.511 ms |
| Process peak RSS through model loading | 1,356.645 MiB | 833.941 MiB |
| Process peak RSS through the complete inference sequence | 1,661.215 MiB | 1,694.496 MiB |

Loading is **47.4% faster** in this setup and its peak is **522.70 MiB lower (38.5%)**. The complete CPU inference sequence instead peaks **33.28 MiB higher (2.0%)**. The benefit is specific to initialization; these results do not establish lower whole-service memory or faster inference. GPU memory, CUDA, and ONNX export were not tested.

All ten processes return exactly the same complete representation results, verification fields other than elapsed time, full model-state hashes, shapes, dtypes, and strides. Inputs remain unchanged.

Official checkpoint: [vgg_face_weights.pth](https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.pth), 580,022,362 bytes.

SHA-256: `17a7821521e0effa44dd4003bcd80787a0ed082ec68649328fe01f1cd80d24c1`.

## How to test

The new 20-case suite uses real Torch serialization and loading, covering current and legacy serialization formats, parameter and buffer values, evaluation mode, predictions, dtype conversion, parameter identity in copy mode, checkpoint version metadata, strict keys, and existing download-error guidance.

Related repository suites on the final source: **39 passed, 1 skipped, 4 deselected**. The skip requires TensorFlow; the deselected cases use the unaffected Facenet and SFace models.

```sh
cd tests/unit
DEEPFACE_BACKEND_ENGINE=pytorch OMP_NUM_THREADS=1 python -m pytest -q \
  test_commons.py test_torch_weight_loading.py test_represent.py \
  -k 'not Facenet and not SFace'
```

Full Pylint 2.15.10: **10.00/10**. Full MyPy 1.14.1: **145 source files passed**. These gates ran on Python 3.10.22, matching CI's Python minor version. Black 24.10.0 at the project's 100-column style and `git diff --check` pass for the new test and changed loader.

The full all-model/download/backend matrix was not run. The baseline has no functional-output failure in this workload: this change removes redundant initialization and checkpoint-copy work.
