"""Off-screen VTK scenes for the examples. Geometry may be any vtkDataSet."""
import numpy as np
from PIL import Image, ImageColor
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLookupTable
from vtkmodules.vtkRenderingCore import (
    vtkActor, vtkDataSetMapper, vtkRenderer, vtkRenderWindow, vtkTextActor,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
import vtkmodules.vtkRenderingFreeType
import vtkmodules.vtkRenderingOpenGL2


# Piecewise RGB transfer functions with a neutral midpoint for signed data.
PALETTES = {
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "plasma": ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"],
    "magma": ["#000004", "#51127c", "#b73779", "#fc8961", "#fcfdbf"],
    "inferno": ["#000004", "#57106e", "#bc3754", "#f98e09", "#fcffa4"],
    "RdBu_r": ["#053061", "#4393c3", "#f7f7f7", "#d6604d", "#67001f"],
    "coolwarm": ["#3b4cc0", "#8db0fe", "#dddddd", "#f4987a", "#b40426"],
}


def rgb(color):
    return np.array(ImageColor.getrgb(color)) / 255


def palette(name):
    anchors = np.array([ImageColor.getrgb(c) for c in PALETTES[name]])
    return np.column_stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(channel)), channel)
                            for channel in anchors.T]).round().astype(np.uint8)


class Scene:
    def __init__(self, shape=(1, 1), size=(900, 700)):
        self.window = vtkRenderWindow()
        self.window.SetOffScreenRendering(True)
        self.window.SetSize(*size)
        self.window_size = size
        rows, cols = shape
        self.views = {}
        self.named_text = {}
        for row in range(rows):
            for col in range(cols):
                view = vtkRenderer()
                view.SetViewport(col / cols, 1-(row+1)/rows, (col+1)/cols, 1-row/rows)
                view.SetBackground(1, 1, 1)
                self.window.AddRenderer(view)
                self.views[row, col] = view
        self.subplot(0, 0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.window.Finalize()

    def subplot(self, row, col):
        self.renderer = self.views[row, col]

    @property
    def camera(self):
        return self.renderer.GetActiveCamera()

    def set_camera(self, position, focus, up):
        self.camera.SetPosition(*position)
        self.camera.SetFocalPoint(*focus)
        self.camera.SetViewUp(*up)
        self.renderer.ResetCameraClippingRange()

    def screenshot(self, path=None):
        self.window.Render()
        capture = vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.ReadFrontBufferOff()
        capture.Update()
        data = capture.GetOutput()
        w, h, _ = data.GetDimensions()
        pixels = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(h, w, 3)[::-1].copy()
        if path is not None:
            Image.fromarray(pixels).save(path)
        return pixels

    def add_mesh(self, mesh, *, color="white", scalars=None, cmap="viridis", clim=None,
                 rgb_values=False, lighting=True, smooth_shading=False, opacity=1.,
                 line_width=1, show_scalar_bar=True, scalar_bar_args=None,
                 ambient=0., diffuse=1., specular=0.):
        mapper = vtkDataSetMapper()
        mapper.SetInputData(mesh)
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*rgb(color))
        prop.SetOpacity(opacity)
        prop.SetLineWidth(line_width)
        prop.SetLighting(lighting)
        prop.SetAmbient(ambient)
        prop.SetDiffuse(diffuse)
        prop.SetSpecular(specular)
        if smooth_shading:
            prop.SetInterpolationToPhong()
        if scalars is None:
            mapper.ScalarVisibilityOff()
        else:
            if mesh.GetPointData().HasArray(scalars):
                mapper.SetScalarModeToUsePointFieldData()
                array = mesh.GetPointData().GetArray(scalars)
            else:
                mapper.SetScalarModeToUseCellFieldData()
                array = mesh.GetCellData().GetArray(scalars)
            mapper.SelectColorArray(scalars)
            if rgb_values:
                mapper.SetColorModeToDirectScalars()
            else:
                limits = array.GetFiniteRange() if clim is None else clim
                lut = vtkLookupTable()
                lut.SetRange(*limits)
                lut.SetNanColor(1, 1, 1, 1)
                rgba = np.column_stack((palette(cmap), np.full(256, 255, np.uint8)))
                lut.SetTable(numpy_to_vtk(rgba, deep=True))
                mapper.SetLookupTable(lut)
                mapper.UseLookupTableScalarRangeOn()
                if show_scalar_bar:
                    self.scalar_bar(lut, scalars, **(scalar_bar_args or {}))
        self.renderer.AddActor(actor)
        return actor

    def scalar_bar(self, lut, label, *, title=None, color="black", title_font_size=16,
                   label_font_size=14):
        bar = vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetTitle(title or label)
        bar.SetOrientationToHorizontal()
        bar.SetPosition(.17, .02)
        bar.SetWidth(.66)
        bar.SetHeight(.12)
        for prop, size in [(bar.GetTitleTextProperty(), title_font_size),
                           (bar.GetLabelTextProperty(), label_font_size)]:
            prop.SetColor(*rgb(color))
            prop.SetFontSize(size)
            prop.ShadowOff()
            prop.ItalicOff()
        self.renderer.AddViewProp(bar)

    def add_text(self, value, *, position=None, font_size=11, color="black", name=None):
        key = (self.renderer, name)
        if name and key in self.named_text:
            actor = self.named_text[key]
        else:
            actor = vtkTextActor()
            self.renderer.AddViewProp(actor)
            if name:
                self.named_text[key] = actor
        actor.SetInput(value)
        prop = actor.GetTextProperty()
        prop.SetColor(*rgb(color))
        prop.SetFontSize(font_size * 2)
        if position is None or position == "lower_left":
            actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
            actor.SetPosition(.025, .975 if position is None else .025)
            if position is None:
                prop.SetVerticalJustificationToTop()
        else:
            actor.SetPosition(*position)
        return actor
