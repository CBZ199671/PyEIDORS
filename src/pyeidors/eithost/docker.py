"""Stdlib Windows and WSL bridge for the CPU and classic PyEIDORS Docker runtimes.

Only the source and the public mesh are mounted, both read-only. Each EitHost
worker gets one long-lived container. Exchange files stay on the host.
"""

import base64
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import wire

ROOT = Path(__file__).resolve().parents[3]


def docker_cli():
    explicit = os.environ.get("PYEIDORS_DOCKER_CLI")
    if explicit:
        return explicit
    if os.name == "nt":
        executable = shutil.which("docker.exe")
        if not executable:
            raise RuntimeError(
                "Docker Desktop is missing. Choose Windows CPU or install Docker Desktop."
            )
        return executable
    if (
        os.getenv("WSL_DISTRO_NAME")
        and not Path("/var/run/docker.sock").exists()
        and not os.getenv("DOCKER_HOST")
        and shutil.which("docker.exe")
    ):
        return "docker.exe"
    return "docker"


def _windows_image(prepare=False):
    """Use a local image. Only an explicit doctor call can import the shipped tar."""
    settings = dict(
        line.split("=", 1)
        for line in (ROOT / "docker/runtime.env")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line and not line.startswith("#")
    )
    cli = docker_cli()
    slim = settings["SLIM_IMAGE"]
    classic = settings["CLASSIC_IMAGE"]
    archive = ROOT / "runtime" / settings["OFFLINE_ARCHIVE"]
    mode = os.environ.get("PYEIDORS_RUNTIME", "auto").lower()
    if mode not in ("auto", "slim", "classic"):
        raise ValueError("PYEIDORS_RUNTIME must be auto, slim or classic")

    def installed(image):
        return (
            subprocess.run(
                [cli, "image", "inspect", image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                **_hidden(),
            ).returncode
            == 0
        )

    if mode != "classic" and installed(slim):
        return slim
    if mode != "classic" and prepare and archive.is_file():
        subprocess.run(
            [cli, "load", "--input", str(archive)],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=145,
            **_hidden(),
        )
        if installed(slim):
            return slim
        raise RuntimeError(f"The bundled archive did not contain {slim}")
    if mode != "slim" and installed(classic):
        return classic
    raise RuntimeError(
        "No local PyEIDORS image. Start Docker Desktop in Linux containers mode "
        "and select the package with the offline image, or choose Windows CPU."
    )


def _hidden():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@lru_cache(maxsize=2)
def docker_image(prepare=False):
    """Workers never build, pull or load images during acquisition."""
    if os.name == "nt":
        return _windows_image(prepare)
    env = dict(os.environ, PYEIDORS_DOCKER_CLI=docker_cli())
    try:
        return subprocess.check_output(
            ["bash", str(ROOT / "scripts/docker-runtime.sh"), "cached"],
            env=env,
            text=True,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Run bash scripts/install-eithost.sh docker before starting EitHost"
        ) from exc


def docker_args(prepare=False):
    cli = docker_cli()
    args = [
        cli,
        "run",
        "--rm",
        "--pull=never",
        "--platform",
        "linux/amd64",
        "--network",
        "none",
        "--read-only",
        "--init",
        "-i",
    ]
    for folder in ("src", "eit_meshes"):
        src = str(ROOT / folder)
        if os.name != "nt" and cli.endswith(".exe"):
            src = subprocess.check_output(["wslpath", "-w", src], text=True).strip()
        args += ["--volume", f"{src}:/root/shared/{folder}:ro"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        args += ["--env", f"{key}={os.environ.get(key, '1')}"]
    return args + [
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONPATH=/root/shared/src",
        docker_image(prepare),
        "/opt/final_venv/bin/python",
        "-u",
        "-m",
        "pyeidors.eithost",
    ]


@lru_cache(maxsize=1)
def _attachment(path, size, mtime):
    # Read only the exact canonical mesh selected by EitHost, never a DataRoot.
    if not path.is_file() or not 8 <= size <= 16 * 1024**2:
        raise ValueError("Invalid bound mesh file size")
    with path.open("rb") as f:
        data = wire.read_bytes(f, size)
    if not data.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError("Bound mesh must be HDF5")
    return base64.b64encode(data).decode("ascii")


def _attach_meshes(payload):
    if b"eithost_bound_mesh" not in payload:
        return payload
    request = json.loads(payload)
    files = {}
    for frame in request.get("requests", [request]):
        bound = frame.get("metadata", {}).get("eithost_bound_mesh")
        if bound and bound["path"] not in files:
            if files:
                raise ValueError("A sequence cannot switch the EitHost DataRoot mesh")
            p = Path(bound["path"])
            stat = p.stat()
            files[bound["path"]] = _attachment(p, stat.st_size, stat.st_mtime_ns)
    if not files:
        return payload
    request["_attached_meshes"] = files
    return wire.encode(request)


class Docker:
    paper = False

    def _command(self, prepare=False):
        return docker_args(prepare) + (["--mesh", "eithost"] if self.paper else [])

    process = None
    counter = 0

    def _call(self, command, payload=None):
        if self.process is None:
            self.process = subprocess.Popen(
                self._command() + ["serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                **_hidden(),
            )
        p = self.process
        self.counter += 1
        ident = str(self.counter)
        wire.send(
            p.stdin,
            {"id": ident, "command": command},
            payload,
            wire.FORMATS.get(command),
        )
        reply = wire.read_header(p.stdout)
        if not reply:
            raise RuntimeError(
                "Docker worker exited. Start Docker and check the selected PyEIDORS environment."
            )
        if reply.get("type") != "done" or reply.get("id") != ident:
            raise RuntimeError("Out-of-order Docker worker response")
        if reply.get("status") != "ok":
            raise wire.BackendError(
                {
                    k: reply.get(k)
                    for k in ("error_origin", "error_type", "error", "traceback")
                }
            )
        if command == "capabilities":
            return reply["metadata"]
        if (
            reply.get("transport") != wire.TRANSPORT
            or reply.get("payload_format") != "hdf5"
        ):
            raise RuntimeError("Missing Docker HDF5 payload")
        return wire.read_bytes(p.stdout, reply["payload_bytes"])

    def capabilities(self):
        return self._call("capabilities")

    def doctor(self, profile):
        result = subprocess.check_output(
            self._command(prepare=True) + ["doctor", "--profile", profile], **_hidden()
        )
        return {**json.loads(result), "docker_image": docker_image(prepare=True)}

    def execute(self, command, payload):
        if wire.FORMATS[command] == "json":
            payload = _attach_meshes(payload)
        return self._call(command, payload)

    def close(self):
        if self.process is not None:
            p = self.process
            try:
                p.stdin.close()
                p.wait(timeout=4)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                p.terminate()
                p.wait()
            finally:
                p.stdout.close()


if __name__ == "__main__":
    raise SystemExit(wire.cli(Docker()))
