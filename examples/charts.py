"""VTK context charts for numerical profiles and flow diagnostics."""
import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkChartsCore import vtkAxis, vtkChartXY
from vtkmodules.vtkCommonDataModel import vtkTable
from vtkmodules.vtkRenderingContext2D import vtkContextActor
import vtkmodules.vtkRenderingContextOpenGL2

from PIL import ImageColor


def chart_xy(renderer, xlabel, ylabel):
    actor = vtkContextActor()
    actor.GetScene().SetRenderer(renderer)
    renderer.AddViewProp(actor)
    chart = vtkChartXY()
    actor.GetScene().AddItem(chart)
    chart.GetAxis(vtkAxis.BOTTOM).SetTitle(xlabel)
    chart.GetAxis(vtkAxis.LEFT).SetTitle(ylabel)
    return chart


def series(chart, x, y, color, width, *, kind=vtkChartXY.LINE, label=None):
    table = vtkTable()
    for name, values in (("x", x), ("y", y)):
        column = numpy_to_vtk(np.asarray(values, dtype=float), deep=True)
        column.SetName(name)
        table.AddColumn(column)
    plot = chart.AddPlot(kind)
    plot.SetInputData(table, 0, 1)
    plot.SetColor(*ImageColor.getrgb(color))
    plot.SetWidth(width)
    if label:
        plot.SetLabel(label)
    return plot
