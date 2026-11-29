# Kernel-augmented smoke prototype

This version estimates the first-ball source integral separately for each velocity query. On CUDA, a fused Warp kernel draws radially stratified samples, interpolates the vorticity grid, and reduces the source Jacobian. On CPU it uses the JAX estimator. A pair of opposite WoS continuations stays in the same walker slot until both legs finish.

Run from the repository root in the project JAX environment. The CUDA path also requires Warp.

```sh
python -m prototypes.kernel_smoke.smoke --grid 16 --steps 1 --walks 8 --source-samples 16
python -m prototypes.kernel_smoke.smoke --render
python -m pytest -q prototypes/kernel_smoke/test_fluid_kernels.py
```

The prototype shares the smoke geometry, advection, diagnostics and rendering with the [fluid examples](../../examples/fluids/README.md). Its default output directory is `outputs/renders/wos/<obstacle>_kernel_smoke/`. The two estimators draw different first-ball samples, so individual velocity estimates can differ even with the same seed.
