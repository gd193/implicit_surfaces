"""Surface factories shared by the example programs."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from surfaces.implicit.lipschitz import lipschitzImplicit, sdfImplicit
from surfaces.implicit.primitives import (
    bbox_sdf,
    capsule_sdf,
    smooth_union,
    sphere_sdf,
    star2d_sdf,
    torus_sdf,
)
from utils.factories import resolve


def field_surface(field, surface_type, dim, params=None, **options):
    """Construct the selected surface class around a (params, point) field."""
    def arrays(value):
        if isinstance(value, dict):
            return {k: arrays(v) for k, v in value.items()}
        return jnp.asarray(value)
    with resolve(field) as fn, resolve(surface_type) as constructor:
        surface = constructor(fn=fn, dim=dim, **options)
    return surface, None if params is None else arrays(params)


def sphere(dim, radius, center=None):
    center = jnp.zeros(dim) if center is None else jnp.asarray(center)
    return sdfImplicit(fn=sphere_sdf, dim=dim), dict(center=center, radius=radius)


def crescent_field(params, point):
    return jnp.maximum(sphere_sdf(params["outer"], point), -sphere_sdf(params["inner"], point))


def staggered_crescents():
    """Two crescent-shaped disk differences related by central inversion."""
    # Circle fits to the two arcs of the upper crescent in the training sketch.
    # Both circles pass through the sketch endpoints (70, 69) and (211, 81).
    tip = jnp.array([-100., 12.]) / 170.
    outer = jnp.array([-.19156856, -.17666593])
    inner = jnp.array([-.25070368, -.87150358])
    params = {
        "outer": dict(center=outer, radius=jnp.linalg.norm(tip - outer)),
        "inner": dict(center=inner, radius=jnp.linalg.norm(tip - inner)),
    }

    def field(p, x):
        return jnp.minimum(crescent_field(p, x), crescent_field(p, -x))

    # Min and max preserve the disks' 1-Lipschitz bound under CSG.
    return lipschitzImplicit(fn=field, lipschitz_bound=1., level_set=0., dim=2), params


def split_ring():
    """Annulus with two staggered slots and a separate off-center disk."""
    params = {
        "outer": dict(center=jnp.array([-.12, -.08]), radius=.45),
        "inner": dict(center=jnp.array([-.12, -.08]), radius=.31),
        "upstream": dict(min_corner=jnp.array([-.65, -.06]), max_corner=jnp.array([-.12, .06])),
        "downstream": dict(min_corner=jnp.array([-.12, -.33]), max_corner=jnp.array([.40, -.21])),
        "island": dict(center=jnp.array([-.035, -.062]), radius=.10),
    }

    def field(p, x):
        ring = jnp.maximum(sphere_sdf(p["outer"], x), -sphere_sdf(p["inner"], x))
        slots = jnp.minimum(bbox_sdf(p["upstream"], x), bbox_sdf(p["downstream"], x))
        return jnp.minimum(jnp.maximum(ring, -slots), sphere_sdf(p["island"], x))

    # CSG preserves the primitive Lipschitz bound, including at the slot corners.
    return lipschitzImplicit(fn=field, lipschitz_bound=1., level_set=0., dim=2), params


def jet_star():
    return sdfImplicit(fn=star2d_sdf, dim=2), dict(center=jnp.array([-.4, 0.]), radius=.35, m=3.)


def primitive(name, dim, scale):
    if name == "ball":
        return sphere(dim, scale)
    if name == "box":
        half = jnp.full(dim, .8 * scale)
        return sdfImplicit(fn=bbox_sdf, dim=dim), dict(min_corner=-half, max_corner=half)
    if name != "capsule":
        raise ValueError(f"Unknown primitive {name!r}")
    endpoint = jnp.array([.72, .25, .2][:dim]) * scale
    return sdfImplicit(fn=capsule_sdf, dim=dim), dict(a=-endpoint, b=endpoint, radius=.42 * scale)


def torus(major=.6, minor=.3):
    return sdfImplicit(fn=torus_sdf, dim=3), dict(center=jnp.zeros(3), major=major, minor=minor)


def polynomial_torus(params, point):
    """Smooth defining function for a ring torus, suitable for Taylor bounds."""
    p = point - params["center"]
    radial = p[0]**2 + p[1]**2
    major2 = params["major"]**2
    return (radial + p[2]**2 + major2 - params["minor"]**2)**2 - 4 * major2 * radial


class BoxWithoutObstacle:
    """WoS queries on the interior of a box minus an implicit obstacle."""
    def __init__(self, obstacle):
        self.dim = obstacle.dim
        self.box = sdfImplicit(fn=bbox_sdf, dim=self.dim)
        self.obstacle = obstacle
        self.step_policy = obstacle.step_policy

    def signed_value(self, params, x):
        return jnp.maximum(self.box.signed_value(params["box"], x),
                           -self.obstacle.signed_value(params["obstacle"], x))

    def obstacle_boundary(self, params, x):
        return -self.obstacle.signed_value(params["obstacle"], x) >= self.box.signed_value(params["box"], x)

    def normal_at(self, params, x):
        return jnp.where(self.obstacle_boundary(params, x), -self.obstacle.normal_at(params["obstacle"], x),
                         self.box.normal_at(params["box"], x))

    def empty_sphere(self, params, x, reach):
        wall, wall_radius, _ = self.box.empty_sphere(params["box"], x, reach)
        solid, solid_radius, clear = self.obstacle.empty_sphere(params["obstacle"], x, reach)
        # The wall distance is exact, so only the obstacle's bound steers the reach.
        return jnp.maximum(wall, -solid), jnp.minimum(wall_radius, solid_radius), clear


SATURN_BLEND = .4


def saturn():
    """Sphere smoothly joined to a tilted ring, with global Lipschitz bound 1."""
    tilt = np.radians(25.)
    rot = jnp.array([[1., 0., 0.], [0., np.cos(tilt), -np.sin(tilt)], [0., np.sin(tilt), np.cos(tilt)]])
    params = {"rotation": rot,
              "planet": {"center": jnp.zeros(3), "radius": jnp.asarray(.42)},
              "ring": {"center": jnp.zeros(3), "major": jnp.asarray(.72), "minor": jnp.asarray(.14)}}

    def fn(p, x):
        return smooth_union(sphere_sdf(p["planet"], x), torus_sdf(p["ring"], p["rotation"] @ x), SATURN_BLEND)

    return lipschitzImplicit(lipschitz_bound=1., fn=fn, level_set=0., dim=3), params


def _network_surface(field, dim, surface_type, options):
    if surface_type is None:
        # The shipped models have no declared global Lipschitz constant.
        if "interval_representation" not in options:
            raise ValueError('Taylor bounds require interval_representation="endpoints" or "midpoint_radius"')
        from surfaces.implicit.jnp_bounded import jnpboundedImplicit
        options.setdefault("autobounds_max_degree", 2)
        options.setdefault("level_set", 0.)
        return jnpboundedImplicit(fn=field, dim=dim, **options), None
    with resolve(surface_type) as constructor:
        return constructor(fn=field, dim=dim, **options), None


def twisted_torus(checkpoint=None, surface_type=None, **options):
    from utils.softplus_field import load_field
    if checkpoint is None:
        checkpoint = Path(__file__).resolve().parents[1] / "assets/models/twisted_torus_twist10_softplus_64k.npz"
    return _network_surface(load_field(checkpoint), 3, surface_type, options)


def armadillo_outline(checkpoint=None, surface_type=None, scale=1., **options):
    """Learned front-view silhouette, uniformly scaled about the origin."""
    from utils.softplus_field import load_field
    if checkpoint is None:
        checkpoint = Path(__file__).resolve().parents[1] / "assets/models/armadillo_outline.npz"
    return _network_surface(load_field(checkpoint, scale), 2, surface_type, options)


def eqx_surface(checkpoint, activation="softplus", dtype="float32", surface_type=None, **options):
    """Load a scalar dense Equinox MLP with its chosen surface implementation."""
    from scripts.eqx_model import load_eqx_mlp
    field, weights = load_eqx_mlp(checkpoint, activation, dtype)
    if weights[-1].shape[0] != 1:
        raise ValueError("an implicit field requires one scalar output")
    return _network_surface(field, weights[0].shape[1], surface_type, options)
