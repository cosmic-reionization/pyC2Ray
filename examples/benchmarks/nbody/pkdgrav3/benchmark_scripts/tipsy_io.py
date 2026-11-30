"""Minimal reader for pkdgrav3 standard (big-endian) tipsy dark-matter files."""
import numpy as np

HEADER = np.dtype([('t', '>f8'), ('n', '>u4'), ('ndim', '>u4'), ('nsph', '>u4'),
                   ('ndark', '>u4'), ('nstar', '>u4'), ('pad', '>u4')])
DARK = np.dtype([('m', '>f4'), ('pos', '>f4', 3), ('vel', '>f4', 3), ('eps', '>f4'), ('phi', '>f4')])

def read_tipsy_dark(fn):
    with open(fn, 'rb') as f:
        h = np.fromfile(f, HEADER, 1)[0]
        p = np.fromfile(f, DARK, h['ndark'])
    return h, p
