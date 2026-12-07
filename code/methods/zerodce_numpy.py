"""Minimal NumPy inference for the trained Zero-DCE baseline.

The manuscript figures must be reproducible from the released artefacts alone.
The reference implementation depends on PyTorch, which is not required for
producing a figure panel: the network is a small stack of 3x3 convolutions with
ReLU activations, so the forward pass can be evaluated with NumPy after the
weights have been read from the PyTorch checkpoint directly.

This module is a figure-generation utility only; it does not alter any
reported metric, and the training code in ``methods/zerodce.py`` remains the
reference implementation.
"""
import collections
import os
import pickle
import zipfile

import numpy as np


class _Unpickler(pickle.Unpickler):
    """Unpickler that tolerates the ``torch`` symbols referenced by the file.

    The checkpoint stores tensors through ``torch._utils._rebuild_tensor_v2``
    and friends.  None of those objects are needed here: the payload is a
    plain dict of names to ``(storage, offset, size, stride)`` tuples, so the
    ``torch`` references are replaced by inert placeholders.
    """

    def find_class(self, module, name):
        if module.startswith("torch"):
            return _Stub
        return super().find_class(module, name)

    def persistent_load(self, pid):
        """Resolve a storage reference to its file name inside the archive.

        PyTorch stores tensor storages as persistent ids of the form
        ``('storage', storage_type, key, location, numel)``; ``key`` is the
        base name of the member inside the archive that holds the bytes.
        """
        if isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == "storage":
            return pid
        return None


class _Stub:
    """Placeholder standing in for a ``torch`` class.

    ``torch._utils._rebuild_tensor_v2`` is the only symbol that carries
    information we need: its arguments give the storage key, the offset, the
    tensor shape and the stride.  The stub therefore records its arguments
    instead of discarding them.
    """

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __reduce__(self):
        return (_Stub, self.args)


def _read_pytorch_checkpoint(path):
    """Return {param_name: numpy array} from a PyTorch .pt checkpoint.

    Handles the plain ``state_dict`` layout (the format used for
    ``data/models/zerodce.pt``) without importing PyTorch.
    """
    out = {}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        # ``data.pkl`` holds the pickle that references the storage files.
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        with z.open(pkl_name) as f:
            obj = _Unpickler(f).load()

        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        for key, value in state.items():
            meta = getattr(value, "args", None)
            if meta is None and isinstance(value, tuple) and len(value) >= 3:
                meta = value
            if meta is None or len(meta) < 3:
                continue
            # rebuild_tensor_v2(storage, storage_offset, size, stride, ...)
            storage = meta[0]
            offset = meta[1]
            size = meta[2]
            storage_key = storage[2] if isinstance(storage, tuple) else storage
            n = int(np.prod(size))
            tensor_name = prefix + "data/" + str(storage_key)
            with z.open(tensor_name) as f:
                raw = f.read()
            buf = np.frombuffer(raw, dtype=np.float32)
            arr = buf[offset: offset + n].reshape(tuple(int(s) for s in size))
            out[key] = np.ascontiguousarray(arr)
    return out


def _conv2d(x, w, b, pad=1):
    """3x3 convolution, 'same' padding, NCHW input."""
    n, c, h, wd = x.shape
    co, ci, kh, kw = w.shape
    if ci != c:
        raise ValueError(f"channel mismatch: weight expects {ci}, got {c}")
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((n, co, h, wd), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += np.einsum(
                "nchw,oc->nohw", xp[:, :, i:i + h, j:j + wd], w[:, :, i, j]
            )
    if b is not None:
        out += b[None, :, None, None]
    return out


def _relu(x):
    return np.maximum(x, 0.0)


def _zero_dce_forward(x, weights):
    """Run the DCENet forward pass and apply the iterative tone curves."""
    def w(name):
        return weights[name]

    x1 = _relu(_conv2d(x, w("conv1.weight"), w("conv1.bias")))
    x2 = _relu(_conv2d(x1, w("conv2.weight"), w("conv2.bias")))
    x3 = _relu(_conv2d(x2, w("conv3.weight"), w("conv3.bias")))
    x4 = _relu(_conv2d(np.concatenate([x2, x3], 1), w("conv4.weight"), w("conv4.bias")))
    x5 = _relu(_conv2d(np.concatenate([x3, x4], 1), w("conv5.weight"), w("conv5.bias")))
    x6 = _relu(_conv2d(np.concatenate([x4, x5], 1), w("conv6.weight"), w("conv6.bias")))
    a = np.tanh(_conv2d(np.concatenate([x5, x6], 1), w("conv7.weight"), w("conv7.bias")))

    r = x
    for i in range(8):
        ai = a[:, 3 * i:3 * i + 3]
        r = r + ai * (r * r - r)
    return r


def zerodce_numpy(img_u8, weights):
    """Enhance a uint8 RGB frame with the trained Zero-DCE checkpoint."""
    x = img_u8.astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    y = _zero_dce_forward(x, weights)
    y = np.clip(y[0].transpose(1, 2, 0), 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


def load_weights(path):
    return _read_pytorch_checkpoint(path)
