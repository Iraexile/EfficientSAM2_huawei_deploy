import numpy as np, glob, json, os
fs = sorted(glob.glob('pc/structured_memory/p0/topk/ma_io/*.npz'))
print('n ma_io files:', len(fs))
d = np.load(fs[0])
print(os.path.basename(fs[0]))
for k in d.files:
    print(' ', k, d[k].shape, d[k].dtype)
# find a frame7 file if named by frame
for f in fs:
    if 'f07' in os.path.basename(f) or 'frame7' in os.path.basename(f):
        print('frame7 example:', f)
        break
