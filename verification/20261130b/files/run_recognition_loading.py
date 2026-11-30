import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent.parent
python = root / "numeric_new/deepface-py/bin/python"
script = root / "numeric_new/benchmark_recognition_loading.py"
for repetition in range(5):
    order = ("baseline", "candidate") if repetition % 2 == 0 else ("candidate", "baseline")
    for model, slug in (("VGG-Face", "vggface"),):
        for kind in order:
            environ = os.environ.copy()
            environ.update(DEEPFACE_HOME=str(root / "numeric_new/deepface-data"),
                           DEEPFACE_BACKEND_ENGINE="pytorch",
                           PYTHONPATH=str(root / ("numeric_new/deepface-baseline" if kind == "baseline" else "numeric_new/deepface")))
            output = root / f"numeric_new/checkpoint-vgg-release-{kind}-{repetition}.json"
            process = subprocess.run([str(python), str(script), model, str(output)],
                                     env=environ, text=True, capture_output=True, check=True)
            print(repetition, kind, process.stdout.strip(), flush=True)
            if process.stderr:
                print(process.stderr, flush=True)
