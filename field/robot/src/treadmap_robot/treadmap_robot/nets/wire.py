"""Messages between the eye and the process of a network: dictionaries of numbers and arrays over a local socket."""

import io

import numpy as np


def pack(message: dict) -> bytes:
    out = io.BytesIO()
    np.savez(out, **message)
    return out.getvalue()


def unpack(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as file:
        return {k: file[k] for k in file.files}
