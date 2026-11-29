"""Compose vector labels and sampled images; export matching PNG and PDF figures."""
import base64
from io import BytesIO
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

from PIL import Image


class Figure:
    def __init__(self, width, height):
        self.svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                              width=str(width), height=str(height))
        self.element("rect", width=width, height=height, fill="white")

    def element(self, tag, **attrs):
        return ET.SubElement(self.svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(self, x, y, text, size, *, color="#182c38", align="start", bold=False, serif=False):
        self.element("text", x=x, y=y, font_size=size, fill=color, text_anchor=align,
                     font_family="serif" if serif else "sans-serif",
                     font_weight="bold" if bold else "normal").text = str(text)

    def line(self, x1, y1, x2, y2, color="#c2cfd0", width=1):
        self.element("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def image(self, pixels, x, y, width, height):
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        node = self.element("image", x=x, y=y, width=width, height=height)
        node.set("{http://www.w3.org/1999/xlink}href",
                 "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())

    def save(self, path, scale=2):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        source = ET.tostring(self.svg)
        for fmt in ("png", "pdf"):
            subprocess.run(["rsvg-convert", "--format", fmt, "--zoom", str(scale if fmt == "png" else 1),
                            "--output", str(path.with_suffix("." + fmt))], input=source, check=True)
