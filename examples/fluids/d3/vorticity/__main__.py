"""Run a 3D vorticity evolution scene."""
import argparse

from examples import geometry
from examples.fluids.stages import add_stage_options, volume_stages
from utils.factories import add_factory, check_surface, factory_value, geometry_name
from . import interior, smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = parser.add_subparsers(dest="experiment", required=True)
    jet = scenes.add_parser("torus", help="jet circulating in a torus")
    flow = scenes.add_parser("twisted-torus", help="interior flow with random initial vorticity")
    custom = scenes.add_parser("interior", help="custom interior flow")
    for command in (jet, flow, custom):
        add_stage_options(command)
    add_factory(jet, "scene")
    add_factory(custom, "scene")
    add_factory(custom, "surface")
    add_factory(flow, "surface")
    exterior = scenes.add_parser("smoke", help="smoke around an implicit obstacle")
    smoke.add_options(exterior)
    args = parser.parse_args()
    try:
        if args.experiment == "smoke":
            return smoke.run_scene(args, exterior)
        if args.experiment == "torus":
            problem = factory_value(args, "scene", interior.torus_jet)
        elif args.experiment == "interior" and (args.scene or args.scene_kwargs is not None):
            if args.surface or args.surface_kwargs is not None:
                parser.error("the scene factory supplies its own surface")
            problem = factory_value(args, "scene")
        else:
            built_in = None
            if args.experiment == "twisted-torus":
                built_in = lambda: geometry.twisted_torus(interval_representation="endpoints")
            pair = factory_value(args, "surface", built_in)
            name = geometry_name(args, "surface", "fluid_twisted_torus" if not args.surface else "fluid_interior")
            problem = interior.interior_flow(pair, name, args.surface or "Neural twisted torus (twist 10)")
        check_surface((problem["surface"], problem["params"]), 3, "signed_value", "empty_sphere", "step_policy")
        if getattr(args, "scene", None):
            problem = dict(problem, name=geometry_name(args, "scene", problem["name"]))
        interior.run3d(**problem, stages=volume_stages(problem["name"], args))
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
