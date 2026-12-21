"""Build the portable application in a fresh Windows staging directory.

Use the managed, unmodified CPython build. Never copy a user's site-packages,
Python startup files, local test outputs, Docker config, or project environments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

PINNED = {"numpy": "1.26.4", "scipy": "1.12.0", "h5py": "3.11.0"}


def configure_manifest(root):
    # The source manifest and WSL commands stay usable by older EitHost builds.
    manifest = root / "pyeidors.backend.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for name, profile in data["profiles"].items():
        profile["windowsRuntime"] = "pyeidors-1.5-win64"
        if name == "cpu-paper":
            profile["displayName"] = "PyEIDORS 1.5 · Windows CPU"
        elif name.startswith("cpu-"):
            profile["displayName"] = profile["displayName"].replace(
                "WSL CPU", "Windows CPU"
            )
    manifest.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def assemble(root, packages):
    if (
        sys.platform != "win32"
        or platform.machine().lower() not in {"amd64", "x86_64"}
        or sys.version_info[:3] != (3, 11, 14)
    ):
        raise SystemExit("Use the managed Windows x64 CPython 3.11.14 build.")
    base = Path(sys.base_prefix)
    target = root / "runtime" / "win64"
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(root / "pyeidors.backend.json", target.parent / "wsl.backend.json")
    configure_manifest(root)
    for name in [
        "python.exe",
        "python3.dll",
        "python311.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ]:
        shutil.copyfile(base / name, target / name)
    # Keep the supported standard library in a single zip to speed up extraction.
    omitted = {
        "__pycache__",
        "site-packages",
        "test",
        "tests",
        "ensurepip",
        "venv",
        "idlelib",
        "tkinter",
        "turtledemo",
    }
    with ZipFile(
        target / "python311.zip", "w", compression=ZIP_DEFLATED, compresslevel=6
    ) as lib:
        for script in (base / "Lib").rglob("*.py"):
            rel = script.relative_to(base / "Lib")
            if omitted.isdisjoint(rel.parts) and rel.name not in (
                "usercustomize.py",
                "sitecustomize.py",
            ):
                lib.write(script, rel.as_posix())
    dlls = target / "DLLs"
    dlls.mkdir()
    for lib in (base / "DLLs").iterdir():
        if lib.suffix.lower() in (".pyd", ".dll") and not lib.name.lower().startswith(
            ("tcl", "tk", "_test", "_tkinter")
        ):
            shutil.copyfile(lib, dlls / lib.name)
    for name, version in PINNED.items():
        for folder in (name, f"{name}-{version}.dist-info", f"{name}.libs"):
            src = packages / folder
            if folder.endswith(".libs") and not src.exists():
                continue
            shutil.copytree(
                src,
                target / "packages" / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "tests",
                    "*.pyc",
                    "direct_url.json",
                    "uv_cache.json",
                    "uv_build.json",
                ),
            )
    # A relative ._pth makes the unpacked directory moveable and isolates it
    # from system and per-user Python packages, registry settings and PYTHONPATH.
    (target / "python311._pth").write_text(
        "python311.zip\nDLLs\n.\npackages\n..\\..\\src\n..\\..\\examples\\eithost\n",
        encoding="ascii",
    )
    (target / "RUNTIME.txt").write_text(
        "Windows AMD64 - CPython 3.11.14\n"
        + "".join(
            f"{k} {v} (see packages/{k}-{v}.dist-info for license)\n"
            for k, v in PINNED.items()
        )
        + "CPython terms: LICENSE.txt\nhttps://github.com/astral-sh/python-build-standalone\n",
        encoding="ascii",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("packages", type=Path)
    args = parser.parse_args()
    assemble(args.root, args.packages)
