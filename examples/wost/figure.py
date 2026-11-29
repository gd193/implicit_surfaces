"""Publication figure for the radial Walk on Stars benchmarks."""
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkLookupTable
from vtkmodules.vtkCommonDataModel import vtkRectf
from vtkmodules.vtkChartsCore import vtkAxis, vtkChartXY, vtkPlotPoints
from vtkmodules.vtkIOExportGL2PS import vtkGL2PSExporter
import vtkmodules.vtkRenderingGL2PSOpenGL2
from examples.charts import chart_xy, series

from examples.visualization import INK, MUTED, TEAL, figure_line, figure_text
from examples.vtk_scene import Scene, rgb


WIDTH, HEIGHT = 2100, 1450


def _map(p, center, field, title, subtitle, cmap, limits, a, b):
    y, diameter = 905, 440
    figure_text(p, title, center, 1194, 32, bold=True, align="center")
    figure_text(p, subtitle, center, 1155, 23, align="center", color=MUTED)
    ny, nx = field.shape
    plane = pv.ImageData(dimensions=(nx + 1, ny + 1, 1),
                         spacing=(diameter / nx, diameter / ny, 1),
                         origin=(center - diameter / 2, y - diameter / 2, 0))
    plane.cell_data["u"] = field.ravel()
    options = dict(cmap=cmap, clim=limits, scalars="u", show_scalar_bar=False,
                   lighting=False)
    p.add_mesh(plane, **options)
    for radius in (a, b):
        ring = pv.Polygon(center=(center, y, 1), radius=diameter / 2 * radius / b,
                          n_sides=512, fill=False)
        p.add_mesh(ring, color=MUTED, line_width=1, lighting=False)

    bar_width = 380
    bar = pv.Plane(center=(center, 648, 0), i_size=bar_width, j_size=14,
                   i_resolution=256, j_resolution=1)
    bar["u"] = np.interp(bar.points[:, 0], [center - bar_width/2, center + bar_width/2], limits)
    p.add_mesh(bar, **options)
    for fraction in (0, .5, 1):
        value = limits[0] + fraction * (limits[1] - limits[0])
        figure_text(p, f"{value:.3f}", center + (fraction - .5) * bar_width,
              605, 22, align="center", color=MUTED)


def _profile_chart(p, col, r, values, ci, dense_r, reference):
    chart = chart_xy(p.renderer, "Radius r", "Signed error" if col else "Solution u(r)")
    chart.SetLayoutStrategy(vtkChartXY.AXES_TO_RECT)
    chart.SetSize(vtkRectf(135 + col * 1008, 175, 865, 285))
    xaxis, yaxis = chart.GetAxis(vtkAxis.BOTTOM), chart.GetAxis(vtkAxis.LEFT)
    padding = .025 * np.ptp(r)
    xaxis.SetBehavior(vtkAxis.FIXED)
    xaxis.SetRange(r[0] - padding, r[-1] + padding)
    xaxis.SetGridVisible(False)
    for axis in (xaxis, yaxis):
        axis.GetTitleProperties().SetFontSize(23)
        axis.GetLabelProperties().SetFontSize(20)
        axis.GetTitleProperties().SetColor(*rgb(INK))
        axis.GetLabelProperties().SetColor(*rgb(MUTED))
    if col:
        span = max(np.max(np.abs(values) + ci) * 1.12, 1e-6)
        yaxis.SetBehavior(vtkAxis.FIXED)
        yaxis.SetRange(-span, span)
    series(chart, dense_r, reference, INK, 3)
    for radius, value, half_width in zip(r, values, ci):
        series(chart, [radius, radius], [value - half_width, value + half_width], TEAL, 2)
    # GL2PS requires per-point colors and produces invalid PDF paths for circles.
    palette = vtkLookupTable()
    palette.SetNumberOfTableValues(1)
    palette.Build()
    palette.SetTableValue(0, *rgb(TEAL), 1)
    dots = series(chart, r, values, TEAL, 6, kind=vtkChartXY.POINTS)
    dots.SetMarkerStyle(vtkPlotPoints.SQUARE)
    dots.SetLookupTable(palette)
    dots.SelectColorArray(dots.GetInput().GetColumnName(0))
    dots.ScalarVisibilityOn()


def render_comparison(path, data, stats, truth):
    """Render the sampled cells, analytical reference and pointwise uncertainty."""
    dim = stats["dimension"]
    a, b = stats["inner_radius"], stats["outer_radius"]
    r, mean = data["profile_r"], data["profile_mean"]
    delta = mean - data["profile_truth"]
    walks = stats["independent_batches_per_radius"] * stats["walks_per_batch"]
    title = "Poisson solution on an annulus" if dim == 2 else "Poisson solution in a spherical shell"
    view = "Planar field" if dim == 2 else "Equatorial slice at z = 0"
    peak = max(np.nanmax(data["estimate"]), truth(b, a, b))
    upper = np.ceil(peak * 100) / 100
    bound = max(.001, np.ceil(np.nanmax(abs(data["error"])) * 1000) / 1000)
    dense_r = np.linspace(a, b, 501)

    # A single viewport keeps GL2PS chart labels aligned with the raster field layer.
    with Scene(size=(WIDTH, HEIGHT)) as p:
        figure_text(p, f"WALK ON STARS   /   {dim}D", 80, 1381, 24, color=TEAL, bold=True)
        figure_text(p, title, 77, 1293, 68, font="times")
        figure_text(p, f"{view}    /    Unit source    /    u = 0 at r = {a:g}    /    Zero outward flux at r = {b:g}",
              80, 1248, 27, color=MUTED)
        figure_line(p, (80, 1234), (WIDTH-80, 1234))
        scale = (0., upper)
        _map(p, 380, data["estimate"], "Monte Carlo estimate",
             f"{stats['map_walks_per_point']:,} walks per cell", "viridis", scale, a, b)
        _map(p, 1050, data["truth"], "Analytical solution",
             "Evaluated at the same cell centers", "viridis", scale, a, b)
        _map(p, 1720, data["error"], "Signed field error",
             f"Estimate minus analytical   /   RMSE {stats['map_rmse']:.4f}", "RdBu_r", (-bound, bound), a, b)
        figure_line(p, (80, 586), (WIDTH-80, 586))
        figure_text(p, "Radial profile", 80, 532, 34, bold=True)
        figure_text(p, "Radial error", 1090, 532, 34, bold=True)
        figure_text(p, f"Analytical curve and sampled means   /   {walks:,} walks per radius",
              80, 495, 23, color=MUTED)
        figure_text(p, "Bars show pointwise 95% sampling intervals around the estimated error",
              1090, 495, 23, color=MUTED)
        _profile_chart(p, 0, r, mean, data["profile_ci95"], dense_r, truth(dense_r, a, b))
        _profile_chart(p, 1, r, delta, data["profile_ci95"], dense_r, np.zeros_like(dense_r))
        figure_line(p, (80, 85), (WIDTH-80, 85))
        figure_text(p, f"{stats['grid']} x {stats['grid']} grid    /    {len(r)} radii    /    "
              f"{stats['independent_batches_per_radius']} independent batches per radius",
              80, 40, 23, color=MUTED)
        figure_text(p, f"Radial RMSE   {stats['profile_rmse']:.5f}", WIDTH-80, 40, 23,
              color=TEAL, bold=True, align="right")

        p.set_camera((WIDTH/2, HEIGHT/2, 4000), (WIDTH/2, HEIGHT/2, 0), (0, 1, 0))
        p.camera.ParallelProjectionOn()
        p.camera.parallel_scale = HEIGHT / 2
        p.screenshot(path.with_suffix(".png"))
        pdf = vtkGL2PSExporter()
        pdf.SetRenderWindow(p.window)
        pdf.SetFilePrefix(str(path))
        pdf.SetFileFormatToPDF()
        pdf.CompressOn()
        pdf.Write3DPropsAsRasterImageOff()
        pdf.Write()
