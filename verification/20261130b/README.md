# Verification for two independent DeepFace improvements

This branch preserves the benchmark and validation evidence for two independent production changes. It changes no production implementation and is not another proposed improvement.

| Improvement | Source commit | Base | Final validation |
| --- | --- | --- | --- |
| Native padding for GhostFaceNet stride-one odd kernels | [da588c31f79b48974f5d18da2ecb8541dc9bc154](https://github.com/Afloat16/deepface/commit/da588c31f79b48974f5d18da2ecb8541dc9bc154) | 8cec026045be164e14b510c55c1264e743dc4999 | 44 new Torch cases; Pylint 10.00; MyPy 145 files |
| VGG-Face checkpoint allocation | [e9b5644c1503097e603e488c85e5d28c311eed7d](https://github.com/Afloat16/deepface/commit/e9b5644c1503097e603e488c85e5d28c311eed7d) | same | 39 related cases passed, 1 TensorFlow-only skipped, 4 unrelated deselected; Pylint 10.00; MyPy 145 files |

Exact source trees are in [source-manifest.json](source-manifest.json). Both changes were tested independently against the common base.

## Evidence

- [files/](files/) contains unchanged measurement scripts, summaries, final logs, full PR descriptions, source records, and deduplication notes.
- [raw-results.tar.xz](raw-results.tar.xz) contains 20 final Ghost/VGG process records, with complete real model embeddings and public API outputs, plus 10 ArcFace experiment records. The ArcFace experiment was withdrawn and is not a published source change or counted contribution.
- [artifact-manifest.json](artifact-manifest.json) records every original file's SHA-256 and length and the compressed archive's SHA-256. Every archived member was checked against its original bytes.
- [model-checkpoints.json](model-checkpoints.json) records exact official weight sources, sizes, and hashes. No model binaries are republished here.

Unpack with `tar -xJf raw-results.tar.xz`.

## Reproduction

Use separate base/candidate source checkouts with the same environment: Python 3.12.14, Torch 2.6.0+cpu, NumPy 1.26.4, OpenCV 4.11.0. The scripts pin CPU 8 and use one Torch intra-op and one inter-op thread. Final lint used Python 3.10.22, Pylint 2.15.10 and MyPy 1.14.1, matching the project tooling.

Set `DEEPFACE_BACKEND_ENGINE=pytorch`, `DEEPFACE_HOME` to the desired weights-cache parent, and `PYTHONPATH` to the checkout being measured. Fetch the official weights into `$DEEPFACE_HOME/.deepface/weights` and verify the hashes before comparing. The unchanged measurement scripts expect the upstream test image directory at `deepface/tests/unit/dataset` relative to the script directory; place a symlink to the checked-out repository there or relocate that data path.

- Ghost: `python benchmark_ghost_padding.py output.json`; two warmups and seven measured calls for each of forward/represent at batch sizes 1 and 8. Five independent process pairs were measured, alternating execution order.
- VGG: `python benchmark_recognition_loading.py VGG-Face output.json`; one fresh public model load per process, then public represent batches 1/4 and verify. The checkpoint is read and hashed and the four source images decoded/resized before the loading timer begins. Five alternating process pairs were measured. `run_recognition_loading.py` preserves the exact original launch sequence; adjust its original workspace paths before rerunning.

Torch meta-context and assign loading are available below the project's declared minimum Torch 2.1.2; actual tests used 2.6.0 CPU. The new loading tests cover copy/assignment modes, float32/float64 conversions, metadata, and legacy BatchNorm counters. Minimum-version, CUDA, and a custom external default-device context were not separately tested.

## Results and limits

Ghost: public represent medians fell from 28.243 to 23.290 ms at batch 1 (17.5%) and from 197.421 to 167.960 ms at batch 8 (14.9%). Full public outputs were identical. Constant-padding operator calls fell from 74 to 8. Its allocation counter is cumulative CPU tensor allocation attributed to that operator, not peak RSS. CUDA/ONNX and the full all-model suite were not run.

VGG: public load median fell from 1845.671 to 970.511 ms (47.4%). Peak RSS through loading fell by 522.70 MiB (38.5%). The complete later CPU inference sequence had a 33.28 MiB / 2.0% HIGHER peak; no overall inference-memory or inference-speed improvement is claimed. Complete loaded tensor values/shapes/dtypes/strides and the public outputs matched. The classifier remains in the loaded model.

An ArcFace extension was reverted before the final VGG source/tests because it loaded more slowly in four of five process pairs. Its excluded experiment and raw records remain available for transparency.

Source branches exist. PR creation returned integration 403. The records contain complete prefilled links and do not claim an opened or merged PR.

