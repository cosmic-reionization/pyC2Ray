"""Reader for pkdgrav3 .fofstats files (TinyGroupTable rows, pkd.h), native little-endian, no header."""
import numpy as np, glob, sys

FOF = np.dtype([('rPot', '<f4', 3), ('minPot', '<f4'), ('rcen', '<f4', 3), ('rcom', '<f4', 3),
                ('vcom', '<f4', 3), ('angular', '<f4', 3), ('inertia', '<f4', 6), ('sigma', '<f4'),
                ('rMax', '<f4'), ('fMass', '<f4'), ('fEnvironDensity0', '<f4'), ('fEnvironDensity1', '<f4'),
                ('rHalf', '<f4'), ('nBH', '<i4'), ('nStar', '<i4'), ('nGas', '<i4'), ('nDM', '<i4'),
                ('iGlobalGid', '<u8')])
assert FOF.itemsize == 136

def read_fofstats(prefix):
    files = sorted(glob.glob(prefix + '.fofstats.*'))
    for f in files:
        sz = len(open(f, 'rb').read())
        assert sz % FOF.itemsize == 0, f"{f}: size {sz} not a multiple of {FOF.itemsize}"
    return np.concatenate([np.fromfile(f, FOF) for f in files]) if files else np.zeros(0, FOF)

if __name__ == '__main__':
    g = read_fofstats(sys.argv[1])
    print(f"{len(g)} groups; nDM min/max = {g['nDM'].min()}/{g['nDM'].max()}")
    print("fMass/nDM constant (all particles same mass)?", np.allclose(g['fMass'] / g['nDM'], g['fMass'][0] / g['nDM'][0]))
    print("positions in [-0.5,0.5)?", np.all(np.abs(g['rPot']) <= 0.5))
    print("|rPot - rcom| median (box units):", np.median(np.abs(g['rPot'] - g['rcom'])))
    print(g[['nDM', 'fMass', 'rMax', 'sigma']][np.argsort(-g['nDM'])][:5])
