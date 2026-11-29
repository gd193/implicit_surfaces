"""Solve and render stages for scenes that cache their volume."""

from examples.wos.common import volume_path


def add_stage_options(parser):
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--solve", action="store_true", help="solve and save a new volume")
    stage.add_argument("--render", action="store_true", help="render the saved volume")


def volume_stages(name, args):
    """By default, solve if the volume is missing, then render."""
    return args.solve or not (args.render or volume_path(name).exists()), not args.solve
