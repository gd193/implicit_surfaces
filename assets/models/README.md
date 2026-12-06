# Neural Implicit Checkpoints

`assets/models/` holds the tracked neural implicit models:

1. **Stanford Bunny** (`bunny_softplus.eqx`) — softplus MLP stored as an Equinox stream for the autobounded surface benchmarks.
2. **Twisted Torus (twist 10)** (`twisted_torus_twist10_softplus_64k.npz` + `.json`) — three width-32 hidden layers (2,273 parameters), scaled Softplus with beta 10, seed 7, trained for 64,000 steps on the twisted field from `scripts/train_twisted_torus.py`. Weights are stored as `w0,b0,...,w3,b3` and load without pickle.
3. **Armadillo outline** (`armadillo_outline.npz`) — a 2D Softplus field fit to the front-view silhouette of the bundled armadillo mesh.

## Armadillo outline

Train from the repository root using JAX, Optax, trimesh, SciPy, and Pillow:

```sh
python -m examples.train_armadillo_outline --out outputs/armadillo_outline.npz
```

The trainer projects all triangles onto the XY plane, centers the silhouette, and scales its longest side to 1.8 in the square `[-1, 1]²`. It samples continuous points in that square and fits interpolated raster distances, negative inside. The loss gives extra weight to points near the zero contour. Use `--mesh path/to/mesh.obj` to train on another mesh in the same projection.

The command writes the weights, a JSON file with training settings and evaluation metrics, and a PNG comparing the predicted interior to a second rasterization. Dark gray shows the shared interior, blue shows missed target pixels, and orange shows excess predicted pixels.

[View the bundled checkpoint’s silhouette comparison](armadillo_outline.png)

For direct JAX inference, load the weights and evaluate the field at an XY point:

```python
import jax.numpy as jnp
from utils.softplus_field import load_field

field = load_field("assets/models/armadillo_outline.npz")
value = field(None, jnp.array([0., 0.])).item()
```

For bounded queries with the project’s 2D surface interface, make `jnp_bounds` importable. With a sibling checkout of `vectorized_autobounds`, run `export PYTHONPATH="../vectorized_autobounds/src${PYTHONPATH:+:$PYTHONPATH}"` from the repository root before starting Python.

```python
import jax.numpy as jnp
from examples.geometry import armadillo_outline

surface, params = armadillo_outline(interval_representation="endpoints")
value = surface.signed_value(params, jnp.array([0., 0.]))
```

Pass `checkpoint="outputs/armadillo_outline.npz"` to use a freshly trained model.

The [width-32 checkpoint](armadillo_outline_w32.npz) has four hidden layers and
3,297 parameters. It reaches 98.05% silhouette IoU on the 513 × 513 evaluation
grid. Select it with `checkpoint="assets/models/armadillo_outline_w32.npz"`.
The [metadata](armadillo_outline_w32.json) records the training settings and
the [silhouette comparison](armadillo_outline_w32.png) shows the fit.

Run this command from the repository root to reproduce the width-32 checkpoint.

```sh
python -m examples.train_armadillo_outline --hidden 32 --steps 64000 \
  --out outputs/armadillo_outline_w32.npz
```

## Twisted torus

| Checkpoint | Twist | Steps | Validation MSE | Mean residual on target surface |
| --- | ---: | ---: | ---: | ---: |
| `twisted_torus_twist10_softplus_64k.npz` | 10 | 64,000 | 0.0001393 | 0.00532 |

Residuals are field values, not world-space distance errors. Training explicitly enabled Triton GEMM.

Reproduce the twisted-torus training run from the repository root:

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
python scripts/train_twisted_torus.py --device gpu --twist 10 --steps 64000 \
  --out assets/models/twisted_torus_twist10_softplus_64k.npz
```

Render a 36-frame normal-shaded orbit (generated outputs in `outputs/` stay gitignored):

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
WARP_CACHE_PATH=/tmp/warp-cache python scripts/render_orbit.py --device gpu \
  --surface examples.geometry:twisted_torus \
  --surface-kwargs '{"checkpoint":"assets/models/twisted_torus_twist10_softplus_64k.npz","interval_representation":"endpoints"}' \
  --width 1080 --height 1080 --frames 36 --fps 12 --samples 2 \
  --max-active-states 4096 --radius 2.5 --height-offset 0.6 \
  --bounds -1 -1 -1 1 1 1 --epsilon 0.0003 --termination geometric \
  --max-steps 256 --trust-region 0.25 \
  --out outputs/renders/twisted_torus_twist10_orbit_1080.gif
```
