import jax.numpy as jnp
import numpy as np

from examples.fluids.d2.vorticity import channel
from examples.geometry import sphere


def test_obstacle_jet_starts_upstream_and_keeps_inlet_vorticity(monkeypatch, tmp_path):
    volume = tmp_path / "volume.npz"
    monkeypatch.setattr(channel, "volume_path", lambda name: volume)
    scene = channel.channel_jet(sphere(2, .5), "disk", "disk")
    scene.update(nx=33, ny=17, steps=2, n_walks=2)
    channel.run(**scene, stages=(True, False))

    x = np.linspace(-1.5, 2.5, scene["nx"])
    y = np.linspace(-1., 1., scene["ny"])
    jet = np.asarray(scene["inflow"].omega(jnp.asarray(y)), dtype=np.float16)
    expected = np.where(x[None, :] <= -.75, jet[:, None], 0.)
    with np.load(volume) as data:
        np.testing.assert_array_equal(data["omega"][0], expected)
        np.testing.assert_array_equal(data["omega"][:, :, 0], np.broadcast_to(jet, (2, len(y))))
