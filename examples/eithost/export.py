"""Portable XDMF volume and self-contained, offline HTML for the paired case."""

from pathlib import Path
import json

import h5py
import numpy as np

from pyeidors.api._extrude import extrude


def write_outputs(folder, mesh, mean, variance, report):
    z = report["kriging"]["display_z"]
    xyz, tet = extrude(mesh.nodes, mesh.cells, z)
    report["tetrahedra"] = len(tet)
    with h5py.File(folder / "volume.h5", "w") as f:
        f["nodes"] = xyz
        f["tetrahedra"] = tet
        f["display_z"] = z
        f["layer_delta_sigma"] = mean
        f["layer_relative_variance"] = variance
        f.attrs["quantity"] = "change relative to unit background"
        f.attrs["representation"] = "two-plane Kriging, normalized model coordinates"
        for name, layer in (("delta_sigma", mean), ("relative_variance", variance)):
            f[name] = np.repeat((layer[:-1] + layer[1:]) * 0.5, 3)
    attributes = "".join(
        f"""
      <Attribute Name="{name}" AttributeType="Scalar" Center="Cell">
        <DataItem Dimensions="{len(tet)}" NumberType="Float" Precision="8" Format="HDF">volume.h5:/{name}</DataItem>
      </Attribute>"""
        for name in ("delta_sigma", "relative_variance")
    )
    (folder / "volume.xdmf").write_text(
        f"""<?xml version="1.0" ?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="Paired EIT - display interpolation" GridType="Uniform">
      <Topology TopologyType="Tetrahedron" NumberOfElements="{len(tet)}">
        <DataItem Dimensions="{len(tet)} 4" NumberType="Int" Precision="4" Format="HDF">volume.h5:/tetrahedra</DataItem>
      </Topology>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="{len(xyz)} 3" NumberType="Float" Precision="8" Format="HDF">volume.h5:/nodes</DataItem>
      </Geometry>{attributes}
    </Grid>
  </Domain>
</Xdmf>
""",
        encoding="utf8",
    )
    data = dict(
        xy=mesh.nodes.tolist(),
        cells=mesh.cells.tolist(),
        z=z,
        delta=mean.tolist(),
        variance=variance.tolist(),
        labels=[report["case"]["planes"][p]["device"] for p in ("lower", "upper")],
        skew=report["kriging"]["pair_skew_milliseconds"],
        block=report["case"]["block"],
        count=len(tet),
        lockedScale=report.get("display_scale"),
        history=[report["planes"][p].get("updates") for p in ("lower", "upper")],
    )
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__PAYLOAD__", payload), encoding="utf8"
    )


def write_single(folder, mesh, values, report):
    """Single-plane export. No synthetic second layer or interpolation."""
    limit = max(1e-12, float(np.abs(values).max()))
    palette = np.array(
        [
            [22, 80, 153],
            [107, 183, 220],
            [246, 246, 235],
            [241, 155, 104],
            [171, 48, 44],
        ]
    )
    palette_t = np.linspace(-limit, limit, len(palette))
    rgb = (
        np.column_stack([np.interp(values, palette_t, c) for c in palette.T])
        .round()
        .astype(int)
    )
    xy = 320 + mesh.nodes * [310, -310]
    shapes = []
    for i, tri in enumerate(mesh.cells):
        points = " ".join(f"{x:.3f},{y:.3f}" for x, y in xy[tri])
        r, g, b = rgb[i]
        shapes.append(
            f'<polygon fill="rgb({r},{g},{b})" stroke="rgb({r},{g},{b})" stroke-width=".6" points="{points}"><title>#{i} Δσ {values[i]:.7g}</title></polygon>'
        )
    block = report["case"]["block"]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PyEIDORS 1.5 · 2D EIT</title>
    <style>body{{max-width:620px;margin:24px auto;padding:0 16px;color:black;
    font:17px "Times New Roman","Microsoft YaHei",serif}}h1{{font-size:26px}}
    button{{float:right;background:white;color:black;font:inherit;padding:3px 14px;border:1px solid black}}
    html[lang=en] .zh,html[lang=zh-CN] .en{{display:none}}
    .legend{{height:10px;border-radius:4px;background:linear-gradient(90deg,#165099,#6bb7dc,#f6f6eb,#f19b68,#ab302c)}}
    .labels{{display:flex;justify-content:space-between;margin-top:7px}}svg{{max-height:65vh;width:100%}}</style>
    <button onclick="document.documentElement.lang=document.documentElement.lang==='en'?'zh-CN':'en'"><span class="en">中文</span><span class="zh">English</span></button>
    <h1 class="en">2D conductivity change Δσ</h1><h1 class="zh">二维电导率变化 Δσ</h1>
    <p class="en">PyEIDORS 1.5 · Cycle {block} · {len(values):,} triangles · Weighted NOSER</p>
    <p class="zh">PyEIDORS 1.5　·　第 {block} 轮　·　{len(values):,} 个三角形　·　加权 NOSER</p>
    <svg viewBox="0 0 640 640" xmlns="http://www.w3.org/2000/svg">{"".join(shapes)}</svg>
    <div class="legend"></div><div class="labels"><span>{-limit:.6g}</span><span>0</span><span>{limit:.6g}</span></div>
    <p class="en">Color indicates change from unit background. Hover over a cell to see its index and value. <a href="report.json">Open numerical report</a></p>
    <p class="zh">颜色表示相对单位背景的模型变化量。悬停可查看单元编号和数值。<a href="report.json">查看数值报告</a></p></html>"""
    (folder / "index.html").write_text(html, encoding="utf8")
