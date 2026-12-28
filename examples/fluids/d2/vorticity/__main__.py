"""Run a 2D vorticity evolution scene."""
import argparse

from examples.fluids.stages import add_stage_options, volume_stages
from utils.factories import add_factory, check_surface, factory_value
from . import channel, curved_channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = parser.add_subparsers(dest="experiment", required=True)
    jet = scenes.add_parser("jet", help="jet past the neural armadillo outline")
    add_stage_options(jet)
    add_factory(jet, "obstacle")
    jet.add_argument("--grid", type=int, nargs=2, metavar=("NX", "NY"), default=(128, 64))
    jet.add_argument("--steps", type=int, default=3)
    jet.add_argument("--walks", type=int, default=64, help="walks per point (even, sampled in pairs)")
    custom = scenes.add_parser("channel", help="channel with user-defined geometry, inflow and wall data")
    add_stage_options(custom)
    add_factory(custom, "scene")
    curved = scenes.add_parser("curved-channel", help="flow through a circle-wave channel")
    curved_channel.add_options(curved)
    args = parser.parse_args()
    try:
        if args.experiment == "curved-channel":
            return curved_channel.run_scene(args, curved)
        if args.experiment == "channel":
            problem = factory_value(args, "scene")
        else:
            problem = channel.obstacle_jet(args, args.grid, args.steps, args.walks)
        check_surface((problem["surface"], problem["geometry"]), 2, "signed_value", "empty_sphere", "step_policy")
        channel.run(**problem, stages=volume_stages(problem["name"], args))
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
