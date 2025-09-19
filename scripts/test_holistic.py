import sys

try:
    import mediapipe as mp
    with mp.solutions.holistic.Holistic(static_image_mode=True) as h:
        print("HOLISTIC_INIT_OK")
except Exception as e:
    print("ERROR:", type(e).__name__, e)
    sys.exit(1)

