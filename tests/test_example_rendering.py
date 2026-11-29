"""Exercise the example renderer in an interpreter without optional plotting backends."""
import subprocess
import sys


def test_scalar_field_without_matplotlib():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["matplotlib"] = None

import numpy as np
from examples.visualization import add_field, xy_view
from examples.vtk_scene import Scene

with Scene(size=(160, 120)) as scene:
    field = add_field(scene, np.array([[0., 1.], [1., 0.]]), (0, 1, 0, 1), "value")
    xy_view(scene)
    before = scene.screenshot()
    field[:] = 0
    after = scene.screenshot()
    assert before.shape == (120, 160, 3)
    assert np.any(before != after)
"""], check=True)
