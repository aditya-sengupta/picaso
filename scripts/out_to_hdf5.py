import numpy as np
import os
import picaso
from os import path
import pickle as pkl
import h5py
import pandas as pd
from tqdm import tqdm

picaso_path = path.dirname(picaso.__path__[0])

def out_to_hdf5(out: dict, f: h5py.File, prefix=""):
    """
    out: the thing we're trying to save
    f: an open h5py file
    prefix: to handle recursive calls
    """
    for k in out.keys():
        if isinstance(out[k], dict):
            out_to_hdf5(out[k], f, k + "_")
        elif isinstance(out[k], str):
            f.attrs[k] = out[k]
        else:
            try:
                f.create_dataset(prefix + k, data=np.array(out[k]))
            except TypeError as e:
                pass
