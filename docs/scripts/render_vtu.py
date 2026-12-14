"""render_vtu.py -- pvpython, headless: one point field of a VTU file as a contour picture (Rainbow Uniform, colour bar
on the right without a title, white background).

vtu:    file to open (str)
field:  point array to colour by (str)
png:    output picture (str)
view:   flat (look along the normal of a flat SG) or iso (an oblique view of a 3-D SG) (str)
"""
import sys

from paraview.simple import (ColorBy, GetActiveViewOrCreate, GetColorTransferFunction, GetScalarBar, Render,
                             ResetCamera, SaveScreenshot, Show, XMLUnstructuredGridReader)

vtu, field, png, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
src = XMLUnstructuredGridReader(FileName=[vtu])
src.UpdatePipeline()
view = GetActiveViewOrCreate("RenderView")
view.ViewSize = [1000, 760]
view.OrientationAxesVisibility = 1
view.UseColorPaletteForBackground = 0
view.Background = [1.0, 1.0, 1.0]
disp = Show(src, view)
ColorBy(disp, ("POINTS", field))
lut = GetColorTransferFunction(field)
lut.ApplyPreset("Rainbow Uniform", True)
disp.RescaleTransferFunctionToDataRange(True, False)
disp.SetScalarBarVisibility(view, True)
sb = GetScalarBar(lut, view)
sb.Title = ""
sb.ComponentTitle = ""
sb.LabelColor = [0.0, 0.0, 0.0]
sb.LabelFontSize = 18
sb.ScalarBarLength = 0.8
sb.WindowLocation = "Any Location"
sb.Position = [0.88, 0.1]
b = src.GetDataInformation().GetBounds()
ext = [b[1] - b[0], b[3] - b[2], b[5] - b[4]]
cen = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
if mode == "flat":
    ax = ext.index(min(ext))
    pos = [cen[k] + (1.0 if k == ax else 0.0) for k in range(3)]
    up = [0.0, 1.0, 0.0] if ax == 2 else [0.0, 0.0, 1.0]
else:
    pos = [cen[0] + 1.0, cen[1] - 0.8, cen[2] + 0.6]
    up = [0.0, 0.0, 1.0]
view.CameraPosition = pos
view.CameraFocalPoint = cen
view.CameraViewUp = up
view.CameraParallelProjection = 1 if mode == "flat" else 0
ResetCamera(view)
Render(view)
lo, hi = src.PointData[field].GetRange(0)
print("%s %s range %.6e .. %.6e" % (vtu.split("/")[-1], field, lo, hi))
SaveScreenshot(png, view, ImageResolution=[1000, 760])
