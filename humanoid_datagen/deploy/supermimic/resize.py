"""Training's image resize without torch: ml-halo generator/data/video_reader.py does
(TF.resize(f / 255, [224, 224]) * 255).to(uint8), i.e. antialiased bilinear (torchvision >= 0.17 default), no crop, truncation."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix


@lru_cache(8)
def _weights(n_in, n_out):
    scale = n_in / n_out
    sup = max(scale, 1.0)
    W = np.zeros((n_out, n_in), np.float32)
    for i in range(n_out):
        c = (i + 0.5) * scale
        x = np.arange(max(int(c - sup + 0.5), 0), min(int(c + sup + 0.5), n_in))
        w = np.maximum(0.0, 1 - np.abs((x - c + 0.5) / sup))
        W[i, x] = w / w.sum()
    return csr_matrix(W)


def train_resize(img, size=(224, 224)):
    """(H, W, 3) uint8 -> size uint8, same colour order."""
    h, w, c = img.shape                                    # horizontal first, in [0, 1], like torch: same truncation
    f = img.astype(np.float32) / 255
    y = (_weights(w, size[1]) @ f.transpose(1, 0, 2).reshape(w, -1)).reshape(size[1], h, c).transpose(1, 0, 2)
    out = (_weights(h, size[0]) @ y.reshape(h, -1)).reshape(size[0], size[1], c)
    return np.clip(out * 255, 0, 255).astype(np.uint8)
