"""Train a small Softplus MLP on a twisted torus; save a portable NPZ checkpoint.

The target is the original notebooks' twisted field (not an exact SDF after
warping). The example surface factory also works with render_orbit.py:
  --surface examples.geometry:twisted_torus
  --surface-kwargs '{"checkpoint":"assets/models/twisted_torus_twist10_softplus_64k.npz","interval_representation":"endpoints"}'
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.softplus_field import check_inference, network, save_checkpoint, train


def twisted_torus(x, major=0.5, minor=0.2, twist=5.):
    import jax.numpy as jnp
    angle = twist*x[..., 1]
    c, s = jnp.cos(angle), jnp.sin(angle)
    u = c*x[..., 0] - s*x[..., 2]
    v = s*x[..., 0] + c*x[..., 2]
    radial = jnp.sqrt(u*u + x[..., 1]**2) - major
    return jnp.sqrt(radial*radial + v*v) - minor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='gpu', help='gpu, gpu:N, or cpu')
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--beta', type=float, default=10., help='softplus(beta*x)/beta')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--domain', type=float, default=1.)
    parser.add_argument('--major', type=float, default=0.5)
    parser.add_argument('--minor', type=float, default=0.2)
    parser.add_argument('--twist', type=float, default=10.)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--out', type=Path, default=Path('assets/models/twisted_torus_twist10_softplus_64k.npz'))
    args = parser.parse_args()
    import math
    for name in ('hidden', 'depth', 'steps', 'batch_size', 'beta', 'lr', 'domain', 'major', 'minor'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f'{name} must be positive and finite')
    if not math.isfinite(args.twist) or args.major <= args.minor:
        parser.error('twist must be finite and major must exceed minor')
    if args.device == 'cpu':
        os.environ['JAX_PLATFORMS'] = 'cpu'
    elif args.device == 'gpu' or (args.device.startswith('gpu:') and args.device[4:].isdigit()):
        os.environ['JAX_PLATFORMS'] = 'cuda'
        if ':' in args.device:
            os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':')[1]
    else:
        parser.error('--device must be gpu, gpu:N, or cpu')
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision', 'highest')
    device = jax.devices()[0]
    if args.device.startswith('gpu') and device.platform != 'gpu':
        raise RuntimeError('GPU training requested but JAX did not select a GPU')
    print(f'Training on {device}', flush=True)

    def target(x):
        return twisted_torus(x, args.major, args.minor, args.twist)

    def sample_batch(key):
        xs = jax.random.uniform(key, (args.batch_size, 3), minval=-args.domain, maxval=args.domain)
        return xs, target(xs)

    params, elapsed = train(3, args, sample_batch)
    inference_error = check_inference(params, args.beta)
    eval_key, surface_key = jax.random.split(jax.random.PRNGKey(args.seed+1000))
    xs = jax.random.uniform(eval_key, (100000, 3), minval=-args.domain, maxval=args.domain)
    error = network(params, xs, args.beta)[..., 0] - target(xs)
    # Invert the twist on exact torus points for an independent surface check.
    angles = jax.random.uniform(surface_key, (10000, 2), minval=0., maxval=2*jnp.pi)
    a, b = angles[:, 0], angles[:, 1]
    u = (args.major+args.minor*jnp.cos(b))*jnp.cos(a)
    v = args.minor*jnp.sin(b)
    y = (args.major+args.minor*jnp.cos(b))*jnp.sin(a)
    c, s = jnp.cos(args.twist*y), jnp.sin(args.twist*y)
    points = jnp.stack((c*u+s*v, y, -s*u+c*v), axis=-1)
    surface_error = jnp.abs(network(params, points, args.beta)[..., 0])
    metadata = {k: v for k, v in vars(args).items() if k != 'out'}
    metadata.update(activation='scaled_softplus', target='twisted_torus', format_version=1,
                    parameter_count=sum(x.size for x in jax.tree.leaves(params)),
                    training_seconds=elapsed, jax_device=str(device),
                    inference_max_abs_error=inference_error, xla_flags=os.environ.get("XLA_FLAGS", ""),
                    device_kind=device.device_kind,
                    validation_mse=float(jnp.mean(error**2)), validation_mae=float(jnp.mean(jnp.abs(error))),
                    surface_residual_mae=float(jnp.mean(surface_error)),
                    surface_residual_p95=float(jnp.quantile(surface_error, .95)))
    save_checkpoint(args.out, params, metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
