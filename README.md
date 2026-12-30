# Implicit surfaces

JAX algorithms for rendering, solving PDEs, simulating flow, sampling surfaces, and extracting meshes from implicit fields. The examples below use analytic signed-distance functions (SDFs), fields with a known Lipschitz bound, and a learned neural field.

## Examples

Select a preview to open the full figure or animation. For commands and scene options, see the [examples guide](examples/README.md).

### Rendering

#### Camera orbits

| Analytic SDF · torus | Neural implicit · twisted torus |
| :---: | :---: |
| [<img src="assets/example_results/rendering/torus.gif" height="180" alt="Camera orbit around a normal-colored analytic torus">](assets/example_results/rendering/torus.gif) | [<img src="assets/example_results/rendering/twisted_torus.gif" height="180" alt="Camera orbit around the normal-colored folds of the learned twisted torus">](assets/example_results/rendering/twisted_torus.gif) |

Both cameras make a full revolution. The colors encode the surface normal at each ray hit. [Orbit renderer](docs/orbit_video.md)

#### Material renders

| Analytic SDFs · three primitives | Neural implicit · twisted torus |
| :---: | :---: |
| [<img src="assets/example_results/rendering/primitives.png" height="180" alt="A diffuse rounded box, metallic torus, and glass sphere on a ground plane">](assets/example_results/rendering/primitives.png) | [<img src="assets/example_results/rendering/twisted_torus_metal.png" height="180" alt="Copper twisted torus on a matte teal floor under a blue sky">](assets/example_results/rendering/twisted_torus_metal.png) |

The same material renderer traces diffuse, reflected, and refracted rays in the SDF scene and reflected rays on the neural field’s zero set. [Reproduce the rendering examples](examples/README.md#rendering)

### Walk on Spheres (WoS)

<table>
  <thead>
    <tr>
      <th width="50%" align="center">2D · disk, square, capsule</th>
      <th width="50%" align="center">3D · ball, cube, capsule</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <a href="assets/example_results/wos/2d/fields.png"><img src="assets/example_results/wos/2d/fields.png" alt="Poisson solutions inside three planar SDF primitives"></a>
      </td>
      <td align="center" valign="top">
        <a href="assets/example_results/wos/3d/fields.png"><img src="assets/example_results/wos/3d/fields.png" alt="Cutaways and near-equatorial slices of three volumetric Poisson solutions"></a>
      </td>
    </tr>
  </tbody>
</table>

The solver estimates the solution of −Δu = 1 using 1,024 walks per interior grid point, with zero potential on each primitive’s boundary. [Primitive datasets and reproduction commands](examples/README.md#primitive-solution-data)

### Walk on Stars (WoSt)

| 2D · annulus | 3D · spherical shell |
| :---: | :---: |
| [![Annulus solution, analytical reference, signed error and radial profiles](assets/example_results/wost/annulus/annulus_comparison.png)](assets/example_results/wost/annulus/annulus_comparison.pdf) | [![Equatorial slice and radial error profile in the spherical shell](assets/example_results/wost/shell/shell_comparison.png)](assets/example_results/wost/shell/shell_comparison.pdf) |

Walks reflect at the outer boundary and terminate at the inner boundary. The radial profiles compare the Monte Carlo estimates with the analytical solutions. [Annulus example](examples/wost/d2.py) · [Shell example](examples/wost/d3.py)

### Monte Carlo fluids

| Star | Disk |
| :---: | :---: |
| [<img src="assets/example_results/fluids/star_jet.webp" width="500" alt="Vorticity and speed around a star obstacle">](assets/example_results/fluids/star_jet.pdf) | [<img src="assets/example_results/fluids/disk_jet.webp" width="500" alt="Vorticity and speed around a disk obstacle">](assets/example_results/fluids/disk_jet.pdf) |
| **Square** | **Capsule** |
| [<img src="assets/example_results/fluids/square_jet.webp" width="500" alt="Vorticity and speed around a square obstacle">](assets/example_results/fluids/square_jet.pdf) | [<img src="assets/example_results/fluids/capsule_jet.webp" width="500" alt="Vorticity and speed around a capsule obstacle">](assets/example_results/fluids/capsule_jet.pdf) |

Each jet enters from the left with initial vorticity confined to x ≤ −0.75. The loops sample 101 frames from each 800-frame run, from t = 0 to t = 19.975. Select a loop to open the final frame as a full-resolution PDF. The plots show advected vorticity and smoothed speed from a Walk on Spheres streamfunction gradient estimate, using 48 walks per query on a 1024 × 512 grid. Each panel’s color scale stays fixed throughout the run. [Fluid examples](examples/fluids/README.md#2d-vorticity-evolution)

| Analytic crescents | Neural double moon |
| :---: | :---: |
| [<img src="assets/example_results/fluids/analytic_crescents_jet.webp" width="500" alt="Vorticity and speed around two analytic crescents">](assets/example_results/fluids/analytic_crescents_jet.pdf) | [<img src="assets/example_results/fluids/double_moon_jet.webp" width="500" alt="Vorticity and speed around two neural crescent obstacles">](assets/example_results/fluids/double_moon_jet.pdf) |

| Analytic split ring | Neural split ring |
| :---: | :---: |
| [<img src="assets/example_results/fluids/split_ring_jet.webp" width="500" alt="Vorticity and speed through the analytic split ring and around its interior island">](assets/example_results/fluids/split_ring_jet.pdf) | [<img src="assets/example_results/fluids/neural_split_ring_jet.webp" width="500" alt="Vorticity and speed through the neural split ring and around its interior island">](assets/example_results/fluids/neural_split_ring_jet.pdf) |

The crescent and split-ring runs use different constant streamfunctions on their solid banks to drive flow through the openings. The neural runs use their respective analytic wall values, with 4,096 walks per query for the cached boundary contribution and 48 per query per frame for the vorticity contribution. [Full neural double-moon video (MP4)](assets/example_results/fluids/double_moon_jet.mp4) · [Full neural split-ring video (MP4)](assets/example_results/fluids/neural_split_ring_jet.mp4)

| Neural Armadillo |
| :---: |
| [<img src="assets/example_results/fluids/armadillo_jet_full.webp" width="500" alt="Vorticity and smoothed speed around the neural Armadillo obstacle">](assets/example_results/fluids/armadillo_jet_full.webp) |

The Armadillo loop samples 101 frames from the full 800-frame run on a 1024 × 512 grid with 48 walks per query.

### Surface sampling

[<img src="assets/example_results/sampling/spheroid/spheroid.png" width="580" alt="Uniform and curvature-weighted samples on a prolate spheroid, with end-on views of the tips">](assets/example_results/sampling/spheroid/spheroid.pdf)

Rays use a global Lipschitz bound to find hits on a prolate spheroid. Two draws from the same hit pool show how curvature weighting concentrates more samples near the tips. [Sampling example](examples/sampling/spheroid.py)

### Mesh extraction

| Marching squares | Dual contouring |
| :---: | :---: |
| [<img src="assets/example_results/meshing/marching_2d.png" width="500" alt="2D marching squares. Plate with a circular cutout and a magnified corner.">](assets/example_results/meshing/marching_2d.pdf) | [<img src="assets/example_results/meshing/dual_2d.png" width="500" alt="2D dual contouring. Plate with a circular cutout and a magnified corner.">](assets/example_results/meshing/dual_2d.pdf) |

Marching squares places vertices on grid edges. Dual contouring fits them to the local tangents, recovering the sharp plate corner visible in the inset.

| Marching cubes | Affine marching cubes | Dual contouring |
| :---: | :---: | :---: |
| [<img src="assets/example_results/meshing/marching_3d.png" width="500" alt="3D marching cubes. Sphere and tilted ring with a close-up of the triangulation.">](assets/example_results/meshing/marching_3d.pdf) | [<img src="assets/example_results/meshing/affine_3d.png" width="500" alt="Affine marching cubes on Saturn with a close-up of the adaptive triangles on the ring.">](assets/example_results/meshing/affine_3d.pdf) | [<img src="assets/example_results/meshing/dual_3d.png" width="500" alt="3D dual contouring. Sphere and tilted ring with a close-up of the triangulation.">](assets/example_results/meshing/dual_3d.pdf) |

The three meshes above show Saturn. Marching cubes and dual contouring use a global Lipschitz bound. Affine marching cubes uses affine arithmetic to certify oblique cuts in larger cells. The plate and Saturn examples allow refinement to depth 8, giving a finest cell width of 1/128.

#### Taylor bounds on a torus

| Degree 1 · Affine marching cubes | Degree 2 · Hermite dual contouring | Degree 3 · Curvature-guided dual contouring |
| :---: | :---: | :---: |
| [<img src="assets/example_results/meshing/taylor1_3d.png" width="500" alt="Degree 1 torus with a close-up of the dense marching cubes triangles.">](assets/example_results/meshing/taylor1_3d.pdf) | [<img src="assets/example_results/meshing/taylor2_3d.png" width="500" alt="Degree 2 torus with a close-up of the Hermite dual contouring triangles.">](assets/example_results/meshing/taylor2_3d.pdf) | [<img src="assets/example_results/meshing/taylor3_3d.png" width="500" alt="Degree 3 torus with a close-up of the curvature-guided triangulation.">](assets/example_results/meshing/taylor3_3d.pdf) |

All three methods mesh the same polynomial torus at depth limit 6 and distance tolerance 0.1. The insets show the same patch. Each run finished with zero unresolved cells. Both the extraction algorithm and the Taylor degree change across the row.

[Reproduce the figures](examples/README.md#mesh-extraction) · [Mesh extraction guide](docs/mesh_extraction.md)
