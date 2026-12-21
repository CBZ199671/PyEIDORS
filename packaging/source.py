"""Publish the reviewed 1.5 file list without depending on Git or a local checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "packaging/public-files.txt"
VERSION = "1.5.0"
PREFIX = "PyEIDORS-1.5/"


def public_files() -> list[tuple[str, Path]]:
    files = []
    seen = set()
    for name in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not name or name.startswith("#"):
            continue
        relative = PurePosixPath(name)
        source = ROOT / relative
        template = ROOT / "packaging/public" / relative
        if len(relative.parts) == 1 and template.is_file():
            source = template
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or ".." in relative.parts
            or "\\" in name
            or ":" in name
            or name.casefold() in seen
            or not source.is_file()
            or source.resolve() != source
        ):
            raise SystemExit(f"Missing, duplicate or unsafe public file: {name}")
        seen.add(name.casefold())
        files.append((name, source))
    return files


def package(source_only: bool = False) -> None:
    files = public_files()
    output = ROOT / "dist"
    output.mkdir(parents=True, exist_ok=True)
    source_zip = output / f"PyEIDORS-{VERSION}-Source.zip"
    with ZipFile(
        source_zip.with_suffix(".tmp"), "w", ZIP_DEFLATED, compresslevel=7
    ) as archive:
        for name, path in files:
            if name.endswith(".cmd"):
                archive.writestr(
                    PREFIX + name,
                    path.read_text(encoding="ascii")
                    .replace("\n", "\r\n")
                    .encode("ascii"),
                )
            else:
                archive.write(path, PREFIX + name)
    source_zip.with_suffix(".tmp").replace(source_zip)
    print(source_zip.name)
    if source_only:
        return
    preview = ROOT / "results/paper-1.5"
    report = json.loads((preview / "report.json").read_text(encoding="utf-8"))
    if (
        report.get("pyeidors") != VERSION
        or report["case"]["block"] != 549
        or report.get("reference_check") != "archived 2D only"
        or report["kriging"].get("interpolation_mode") != "stable"
        or report["kriging"]["neighborhood_size"] != 3
        or report["kriging"]["guarded_values"] != 0
        or not report["exact_source_planes"]
        or report.get("tetrahedra") != 31800
    ):
        raise SystemExit("Run the round 549 reference check before packaging.")
    wheel = output / "pyeidors-1.5.0-py3-none-any.whl"
    if not wheel.is_file():
        raise SystemExit("Build the wheel first with uv build --wheel.")
    target = output / f"PyEIDORS-{VERSION}-EitHost.zip"
    with ZipFile(
        target.with_suffix(".tmp"), "w", ZIP_DEFLATED, compresslevel=7
    ) as archive:
        for language in ("", ".zh-CN"):
            quick = (ROOT / f"packaging/QUICKSTART{language}.md").read_text(
                encoding="utf-8"
            )
            archive.writestr(
                PREFIX + f"README{language}.md",
                quick.replace("](../", "](").replace("](QUICKSTART", "](README"),
            )
        with ZipFile(source_zip) as source:
            for item in source.infolist():
                if item.filename not in {
                    PREFIX + "README.md",
                    PREFIX + "README.zh-CN.md",
                }:
                    archive.writestr(item, source.read(item))
        archive.write(wheel, PREFIX + "sdk/" + wheel.name)
        for name in ("index.html", "report.json", "volume.xdmf", "volume.h5"):
            archive.write(preview / name, PREFIX + "preview/" + name)
    target.with_suffix(".tmp").replace(target)
    print(target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    package(parser.parse_args().source_only)
