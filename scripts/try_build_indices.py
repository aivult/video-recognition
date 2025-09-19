from video_analyzer.holistic_features import build_face_indices
m = build_face_indices()
print('OK_KEYS', sorted(list(m.keys()))[:6], '... count', len(m))
print('MOUTH_CORNER_IDX', m['mouth_corner_indices'])
print('IRIS_LEFT', m['left_iris_indices'])
