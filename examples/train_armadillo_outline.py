"""Train a 2D Softplus field on the orthographic silhouette of a triangle mesh."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import trimesh

from utils.softplus_field import check_inference, network, save_checkpoint, train


def silhouette_distance(mesh_path, resolution):
    mesh = trimesh.load_mesh(mesh_path, process=False)
    xy = mesh.vertices[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    extent = np.max(hi - lo)
    if extent == 0 or not len(mesh.faces):
        raise ValueError("Mesh must have a nonempty XY projection")
    # Keep aspect ratio, center the silhouette, and leave 10% clearance.
    xy = (xy - (lo + hi) / 2) * (1.8 / extent)
    spacing = 2 / (resolution - 1)
    pixels = np.rint((xy + 1) / spacing).astype(int)
    # Row index increases with world y. Flip only when displaying the image.
    canvas = Image.new("1", (resolution, resolution))
    draw = ImageDraw.Draw(canvas)
    for triangle in pixels[mesh.faces]:
        draw.polygon(triangle.ravel().tolist(), fill=1)
    inside = np.asarray(canvas)
    # Put the interface midway between adjacent interior and exterior samples.
    distances = np.where(inside, 0.5 - distance_transform_edt(inside),
                         distance_transform_edt(~inside) - 0.5)
    return (spacing * distances).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("assets/meshes/armadillo.obj"))
    parser.add_argument("--out", type=Path, default=Path("outputs/armadillo_outline.npz"))
    parser.add_argument("--resolution", type=int, default=1025)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--beta", type=float, default=10.)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.hidden, args.depth) < 1 or args.resolution < 8:
        parser.error("Use positive training dimensions and resolution >= 8")
    if not all(np.isfinite(x) and x > 0 for x in (args.beta, args.lr)):
        parser.error("beta and lr must be finite and positive")
    if args.out.suffix != ".npz":
        parser.error("--out should end in .npz")
    jax.config.update("jax_default_matmul_precision", "highest")
    distances = jnp.asarray(silhouette_distance(args.mesh, args.resolution))

    def sample_batch(key):
        xy = jax.random.uniform(key, (args.batch_size, 2), minval=-1., maxval=1.)
        indices = (xy + 1.) * ((args.resolution - 1) / 2)
        return xy, map_coordinates(distances, (indices[:, 1], indices[:, 0]), order=1)

    params, elapsed = train(2, args, sample_batch)
    inference_error = check_inference(params, args.beta)
    # Rasterize the mesh again at the evaluation grid's own resolution.
    reference = silhouette_distance(args.mesh, 513)
    axis = jnp.linspace(-1., 1., reference.shape[0])
    xy = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
    predict = jax.jit(lambda row: network(params, row, args.beta)[:, 0])
    prediction = np.stack([np.asarray(predict(row)) for row in xy])
    target, fit = reference < 0, prediction < 0
    iou = np.count_nonzero(target & fit) / np.count_nonzero(target | fit)
    metadata = dict(vars(args), mesh=str(args.mesh), target="xy_silhouette", domain=[-1, 1],
                    activation="scaled_softplus", format_version=1, training_seconds=elapsed,
                    evaluation_resolution=len(axis), silhouette_iou=iou,
                    validation_mae=float(np.abs(reference - prediction).mean()),
                    inference_max_abs_error=inference_error)
    del metadata["out"]
    save_checkpoint(args.out, params, metadata)
    # Dark pixels agree. Blue pixels are missing, orange pixels are excess.
    palette = np.uint8([[249, 249, 249], [46, 116, 171], [232, 121, 47], [44, 50, 57]])
    Image.fromarray(palette[target.astype(int) + 2 * fit][::-1]).save(args.out.with_suffix(".png"))
    print(f"Saved {args.out} | silhouette IoU {iou:.4f} | field MAE {metadata['validation_mae']:.5f}")


if __name__ == "__main__":
    main()
