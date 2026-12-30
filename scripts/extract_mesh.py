"""Extract a mesh from an implicit field and write it to OBJ.

Usage:
    python scripts/extract_mesh.py --surface sphere --extractor mc --resolution 64 --out sphere.obj
    python scripts/extract_mesh.py --surface torus --extractor curvature-dc --tolerance .1 --max-depth 6 --out torus.obj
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


# Resolve factories only after the requested JAX device has been selected.
EXTRACTORS = {
    "mc": ("make_marching_cubes", None),
    "certified-mc": ("make_certified_marching_cubes", None),
    "certified-dc": ("make_certified_dual_contouring", None),
    "affine-mc": ("make_certified_affine_marching_cubes", 1),
    "hermite-dc": ("make_certified_hermite_dual_contouring", 2),
    "curvature-dc": ("make_certified_curvature_dual_contouring", 3),
}


def _sphere_field(params, point):
    p = point - params["center"]
    return (p**2).sum() - params["radius"]**2


def _torus_field(params, point):
    p = point - params["center"]
    radial = p[0]**2 + p[1]**2
    major2 = params["major"]**2
    return (radial + p[2]**2 + major2 - params["minor"]**2)**2 - 4 * major2 * radial


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract a sphere or torus. Taylor methods (affine-mc, hermite-dc, curvature-dc) "
                    "use polynomial fields. The others use signed distance fields, so switching "
                    "from certified-dc to hermite-dc changes both the field and the extractor.")
    p.add_argument("--surface", default="sphere", choices=["sphere", "torus"])
    p.add_argument("--extractor", default="certified-dc", choices=EXTRACTORS)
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

    import meshExtractor
    from surfaces.implicit.primitives import sphere_sdf, torus_sdf

    name, degree = EXTRACTORS[args.extractor]
    factory = getattr(meshExtractor, name)
    print(f"JAX devices: {[d.platform for d in jax.devices()]}")

    if args.surface == "sphere":
        params = {"center": jnp.zeros(3, dtype=jnp.float32), "radius": jnp.float32(1.0)}
    else:
        params = {
            "center": jnp.zeros(3, dtype=jnp.float32),
            "major": jnp.float32(0.65),
            "minor": jnp.float32(0.25),
        }

    b = float(args.bounds)
    bounds = ((-b, -b, -b), (b, b, b))
    t0 = time.time()
    if degree is not None:
        from surfaces.implicit.jnp_bounded import jnpboundedImplicit
        # Smooth polynomial defining functions avoid SDF singularities on the axes.
        field = _sphere_field if args.surface == "sphere" else _torus_field
        surface = jnpboundedImplicit(degree, fn=field, dim=3, level_set=0., interval_representation="endpoints")
        print(f"Taylor degree {degree}, polynomial {args.surface}, FP32")
    else:
        from surfaces.implicit.lipschitz import sdfImplicit
        field = sphere_sdf if args.surface == "sphere" else torus_sdf
        surface = sdfImplicit(fn=field, dim=3)
    if args.extractor == "mc":
        mesh = factory(surface, bounds, resolution=args.resolution)(params)
    else:
        mesh, unresolved = factory(surface, bounds, tolerance=args.tolerance, max_depth=args.max_depth)(params)
        print(f"{len(unresolved)} unresolved boxes")
    dt = time.time() - t0

    print(f"extracted {len(mesh.elements)} triangles, {len(mesh.vertices)} vertices in {dt:.2f}s")
    meshExtractor.write_obj(args.out, mesh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
