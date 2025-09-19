from pathlib import Path
import mediapipe as mp

pkg = Path(mp.__file__).parent
models = list(pkg.rglob("*.tflite"))
print("MP_PACKAGE:", pkg)
print("TFLITE_COUNT:", len(models))
for p in sorted(models)[:10]:
    print("MODEL:", p.relative_to(pkg))

