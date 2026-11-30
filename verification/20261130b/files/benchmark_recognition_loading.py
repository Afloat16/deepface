import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
import torch
from deepface import DeepFace
from deepface.models.facial_recognition.pytorch import TorchFacialRecognition

os.sched_setaffinity(0, {8})
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
name, destination = sys.argv[1:]
module_name = "ArcFace" if name == "ArcFace" else "VGGFace"
module = importlib.import_module("deepface.models.facial_recognition.pytorch." + module_name)
weight_name = "arcface_weights.pth" if name == "ArcFace" else "vgg_face_weights.pth"
weight_path = Path(os.environ["DEEPFACE_HOME"]) / ".deepface/weights" / weight_name
digest = hashlib.sha256()
with weight_path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
del chunk

size = 112 if name == "ArcFace" else 224
dataset = Path(__file__).parent / "deepface/tests/unit/dataset"
images = [cv2.resize(cv2.imread(str(dataset / f"img{i}.jpg")), (size, size)) for i in range(1, 5)]
originals = [image.copy() for image in images]
start_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
start = time.perf_counter_ns()
start_cpu = time.thread_time_ns()
client = DeepFace.build_model(name)
load_cpu_ns = time.thread_time_ns() - start_cpu
load_ns = time.perf_counter_ns() - start
load_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
assert not any(value.is_meta for value in client.model.state_dict().values())
assert all(not child.training for child in client.model.modules())

cases = []
for batch in (1, 4):
    image_input = images[0] if batch == 1 else np.stack(images)
    cases.append({"name": "DeepFace.represent", "batch": batch,
                  "output": DeepFace.represent(image_input, model_name=name, detector_backend="skip"),
                  "process_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
cases.append({"name": "DeepFace.verify", "batch": 2,
              "output": DeepFace.verify(images[0], images[1], model_name=name,
                                        detector_backend="skip", distance_metric="cosine")})
inference_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# Verification wall time is variable and not part of the numerical result.
cases[-1]["output"].pop("time", None)
assert all(np.array_equal(left, right) for left, right in zip(images, originals))

state_digest = hashlib.sha256()
total_tensor_bytes = 0
state_layout = []
for key, value in client.model.state_dict().items():
    array = value.detach().numpy()
    assert array.flags.c_contiguous
    state_digest.update(key.encode())
    state_digest.update(str((array.shape, array.dtype)).encode())
    state_digest.update(memoryview(array).cast("B"))
    total_tensor_bytes += array.nbytes
    state_layout.append([key, list(array.shape), str(array.dtype), list(array.strides)])

result = {"model": name, "module": module.__file__, "torch": torch.__version__,
          "numpy": np.__version__, "cv2": cv2.__version__, "affinity": [8],
          "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
          "checkpoint_sha256": digest.hexdigest(), "checkpoint_size": weight_path.stat().st_size,
          "state_sha256": state_digest.hexdigest(), "state_tensor_bytes": total_tensor_bytes,
          "state_layout": state_layout,
          "start_peak_kib": start_peak, "load_peak_kib": load_peak,
          "after_inference_peak_kib": inference_peak, "load_ns": load_ns, "load_cpu_ns": load_cpu_ns,
          "all_state_materialized": True, "all_modules_eval": True, "inputs_unchanged": True,
          "source_files_sha256": {str(Path(source)): hashlib.sha256(Path(source).read_bytes()).hexdigest()
                                  for source in (module.__file__, TorchFacialRecognition.__file__)},
          "cases": cases}
Path(destination).write_text(json.dumps(result))
print(name, "load_ms", load_ns / 1e6, "load_peak_kib", load_peak, "inference_peak_kib", inference_peak)
