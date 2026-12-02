"""Run a 2D vorticity evolution scene."""
import argparse

from examples.geometry import jet_star
from examples.fluids.stages import add_stage_options, volume_stages
from utils.factories import add_factory, check_surface, factory_value, geometry_name
from . import channel, curved_channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = parser.add_subparsers(dest="experiment", required=True)
    star = scenes.add_parser("star-channel", help="jet past a star")
    add_stage_options(star)
    add_factory(star, "obstacle")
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
            obstacle = check_surface(factory_value(args, "obstacle", jet_star), 2, "signed_value", "empty_sphere")
            problem = channel.channel_jet(obstacle, geometry_name(args, "obstacle", "fluid_2d"), args.obstacle or "a star")
        check_surface((problem["surface"], problem["geometry"]), 2, "signed_value", "empty_sphere")
        channel.run(**problem, stages=volume_stages(problem["name"], args))
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
