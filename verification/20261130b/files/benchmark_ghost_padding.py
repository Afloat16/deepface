import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from deepface import DeepFace
from deepface.models.facial_recognition.pytorch import GhostFaceNet

os.sched_setaffinity(0, {8})
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
client = DeepFace.build_model("GhostFaceNet")
dataset = Path(__file__).parent / "deepface/tests/unit/dataset"
images = [cv2.resize(cv2.imread(str(dataset / f"img{i}.jpg")), (112, 112))
          for i in range(1, 9)]
weight_path = Path(os.environ["DEEPFACE_HOME"]) / ".deepface/weights/ghostfacenet_v1.pth"
result = {
    "module": GhostFaceNet.__file__, "torch": torch.__version__,
    "numpy": np.__version__, "cv2": cv2.__version__, "affinity": [8],
    "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
    "checkpoint_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
    "cases": [], "padding_profile": [],
}
for batch in (1, 8):
    pixels = np.stack(images[:batch])
    floats = pixels.astype(np.float32) / 255
    source_pixels = pixels[0] if batch == 1 else pixels
    source_floats = floats[0] if batch == 1 else floats
    pixel_before, float_before = pixels.copy(), floats.copy()
    cases = [
        ("client_forward", lambda: client.forward(source_floats)),
        ("public_represent", lambda: DeepFace.represent(
            source_pixels, model_name="GhostFaceNet", detector_backend="skip")),
    ]
    for name, operation in cases:
        for _ in range(2):
            operation()
        times, cpu_times = [], []
        for _ in range(7):
            start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()
            output = operation()
            cpu_times.append(time.thread_time_ns() - cpu_start)
            times.append(time.perf_counter_ns() - start)
        assert np.array_equal(pixels, pixel_before) and np.array_equal(floats, float_before)
        result["cases"].append({
            "name": name, "batch": batch, "wall_ns": times,
            "median_ns": statistics.median(times), "cpu_ns": cpu_times,
            "median_cpu_ns": statistics.median(cpu_times), "output": output,
            "inputs_unchanged": True,
        })
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as measured:
        client.forward(source_floats)
    padding = [event for event in measured.key_averages() if event.key == "aten::constant_pad_nd"]
    assert len(padding) == 1
    result["padding_profile"].append({
        "batch": batch, "calls": padding[0].count,
        "gross_padding_allocated_bytes": padding[0].cpu_memory_usage,
    })
with open(sys.argv[1], "w") as stream:
    json.dump(result, stream)
