"""Extract a mesh from an implicit field and write it to OBJ.

Usage:
    python scripts/extract_mesh.py --surface sphere --extractor mc --resolution 64 --out sphere.obj
    python scripts/extract_mesh.py --surface torus --extractor certified-dc --tolerance .15 --max-depth 6 --out torus.obj
"""
import argparse
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__" and not __package__:
    scripts_dir = Path(__file__).resolve().parent
    # Remove scripts/ so its profile package cannot shadow the standard library.
    if str(scripts_dir) in sys.path:
        sys.path.remove(str(scripts_dir))
    sys.path.insert(0, str(scripts_dir.parent))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--surface", default="sphere", choices=["sphere", "torus"])
    p.add_argument("--extractor", default="certified-dc", choices=["mc", "certified-mc", "certified-dc"])
    p.add_argument("--resolution", type=int, help="Cells per axis, mc only (default 64)")
    p.add_argument("--max-depth", type=int, help="Subdivision limit, certified only (default 6)")
    p.add_argument("--tolerance", type=float, help="World-space distance tolerance, certified only (default 0.15)")
    p.add_argument("--bounds", type=float, default=1.5, help="Half-width of root box")
    p.add_argument("--out", default="mesh.obj")
    p.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    args = p.parse_args()
    if args.extractor == "mc":
        if args.max_depth is not None or args.tolerance is not None:
            p.error("mc takes --resolution, not --max-depth or --tolerance")
        args.resolution = 64 if args.resolution is None else args.resolution
    else:
        if args.resolution is not None:
            p.error(f"{args.extractor} takes --max-depth and --tolerance, not --resolution")
        args.max_depth = 6 if args.max_depth is None else args.max_depth
        args.tolerance = .15 if args.tolerance is None else args.tolerance
    return args


def main():
    args = parse_args()
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"

    import jax
    import jax.numpy as jnp

    from meshExtractor import (make_certified_dual_contouring, make_certified_marching_cubes, make_marching_cubes,
                               write_obj)
    from surfaces.implicit.primitives import sphere_sdf, torus_sdf

    print(f"JAX devices: {[d.platform for d in jax.devices()]}")

    if args.surface == "sphere":
        field = sphere_sdf
        params = {"center": jnp.zeros(3, dtype=jnp.float32), "radius": jnp.float32(1.0)}
    else:
        field = torus_sdf
        params = {
            "center": jnp.zeros(3, dtype=jnp.float32),
            "major": jnp.float32(0.65),
            "minor": jnp.float32(0.25),
        }

    b = float(args.bounds)
    bounds = ((-b, -b, -b), (b, b, b))
    t0 = time.time()
    from surfaces.implicit.lipschitz import sdfImplicit
    surface = sdfImplicit(fn=field, dim=3)
    if args.extractor == "mc":
        mesh = make_marching_cubes(surface, bounds, resolution=args.resolution)(params)
    else:
        factory = (make_certified_marching_cubes if args.extractor == "certified-mc"
                   else make_certified_dual_contouring)
        mesh, unresolved = factory(surface, bounds, tolerance=args.tolerance, max_depth=args.max_depth)(params)
        print(f"{len(unresolved)} unresolved boxes")
    dt = time.time() - t0

    print(f"extracted {len(mesh.elements)} triangles, {len(mesh.vertices)} vertices in {dt:.2f}s")
    write_obj(args.out, mesh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
