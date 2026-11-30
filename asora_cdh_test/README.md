# Test for issue #49 (temporary branch, not for merging)

Branch `test-asora-cdh-init` = `fix-asora-cdh-init` (the fix: `cdh_dev` zeroed in
`device_init`) plus a test-only switch: `ASORA_CDH_FILL=nan` fills `cdh_dev` with NaN
instead, which simulates stale device memory on any GPU.

Build this branch into its own directory (so the regular install is untouched), for
example with the same commands as your normal CUDA build but:

```bash
pip install --no-deps --no-build-isolation --target $PWD/../pyc2ray-cdhtest .
export PYTHONPATH=$PWD/../pyc2ray-cdhtest        # use it only where needed
```

Then on one GPU, from the repository root:

```bash
# 1. buffer filled with NaN: expect non-finite rates in (nearly) every cell
ASORA_CDH_FILL=nan PYTHONPATH=$PWD/../pyc2ray-cdhtest python asora_cdh_test/cdh_nan_test.py
# 2. buffer zeroed (the fix): expect 0 non-finite cells
PYTHONPATH=$PWD/../pyc2ray-cdhtest python asora_cdh_test/cdh_nan_test.py --save phi_fixed.npy
# 3. the unfixed build (regular install of main), same problem
python asora_cdh_test/cdh_nan_test.py --save phi_main.npy
python asora_cdh_test/cdh_nan_test.py --compare phi_fixed.npy phi_main.npy   # expect ~1e-16
```

Repeat 1 and 2 with `--mesh-size 256`. Each script line prints which pyC2Ray it imported.

Results on Dardel (MI250X, HIP build of the same fix): 1 → 10⁶ of 10⁶ cells non-finite
(N_mesh = 100) and 1.1×10⁷ of 1.7×10⁷ (N_mesh = 256); 2 → 0; 3 → 4×10⁻¹⁶;
`pytest tests` 33/33 passed.
