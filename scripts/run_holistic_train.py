from pathlib import Path
from video_analyzer.holistic_features import extract_face_features_for_path

inputs = Path('/Users/aadavtyan/Documents/Personal/Video/data/first-impressions-v2/train')
out = Path('/Users/aadavtyan/Documents/Personal/Video/out/holistic')

outs = extract_face_features_for_path(inputs, out)
print('WROTE', len(outs), 'files')
