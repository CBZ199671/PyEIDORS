"""EitHost JSON lines + exact-length binary frames. Standard library only.

The WSL/Docker adapter and the native solver deliberately share this boundary.
No logging, shell progress indicators or terminal emulation may touch stdout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

from .. import __version__

TRANSPORT = "memory_hdf5_v1"
LIMIT = 256 * 1024 * 1024
MAX_HEADER = 64 * 1024
FORMATS = {
    "reconstruct": "json",
    "reconstruct_sequence": "json",
    "pseudo3d_kriging": "hdf5",
}


class BackendError(Exception):
    """An error reported by the container, with its original traceback."""

    def __init__(self, message):
        self.message = message
        super().__init__(message.get("error", "Container worker failed"))


def encode(obj):
    return json.dumps(
        obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def read_header(stream):
    line = stream.readline(MAX_HEADER + 1)
    if not line:
        return None
    if len(line) > MAX_HEADER or not line.endswith(b"\n"):
        raise ValueError("Worker header truncated or longer than 64 KiB")
    header = json.loads(line.decode("utf-8-sig"))
    if not isinstance(header, dict):
        raise ValueError("Expected JSON object header")
    return header


def read_bytes(stream, size):
    if type(size) is not int or not 0 < size <= LIMIT:
        raise ValueError("Worker payload must be positive and at most 256 MiB")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Truncated worker payload")
    return data


def send(stream, header, data=None, fmt="hdf5"):
    if data is not None:
        if not 0 < len(data) <= LIMIT:
            raise ValueError("Invalid worker payload size")
        header = dict(
            header, transport=TRANSPORT, payload_bytes=len(data), payload_format=fmt
        )
    line = encode(header) + b"\n"
    if len(line) > MAX_HEADER:
        raise ValueError("Worker response header too large")
    stream.write(line)
    if data is not None:
        stream.write(data)
    stream.flush()


def failure(exc):
    if isinstance(exc, BackendError):
        return exc.message
    return dict(
        error_origin="backend",
        error_type=type(exc).__name__,
        error=(str(exc) or repr(exc))[:2000],
        traceback=traceback.format_exc()[-12000:],
    )


def file_call(engine, command, src, dst):
    # For Docker these are WSL paths. Only this process touches the exchange.
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("Input and output paths must differ")
    with src.open("rb") as f:
        data = read_bytes(f, os.fstat(f.fileno()).st_size)
    result = engine.execute(command, data)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dst.parent, prefix=".pyeidors-", delete=False
    ) as tmp:
        temp_path = Path(tmp.name)
        try:
            tmp.write(result)
            tmp.close()
            os.replace(temp_path, dst)
        finally:
            temp_path.unlink(missing_ok=True)


def serve(engine, source=None, sink=None):
    source = source or sys.stdin.buffer
    sink = sink or sys.stdout.buffer
    while True:
        header = read_header(source)
        if header is None:
            return
        ident, command = header.get("id"), header.get("command")
        done = {"id": ident, "type": "done", "status": "ok"}
        # Framing errors are fatal. Never parse a remaining binary tail as JSON.
        binary = "payload_bytes" in header
        data = read_bytes(source, header["payload_bytes"]) if binary else None
        try:
            if not isinstance(ident, str) or not ident.strip() or len(ident) > 2048:
                raise ValueError("Invalid worker request id")
            if binary or "transport" in header:
                if (
                    command not in FORMATS
                    or not binary
                    or header.get("transport") != TRANSPORT
                    or header.get("payload_format") != FORMATS[command]
                ):
                    raise ValueError("Invalid command, transport or payload_format")
                result = engine.execute(command, data)
                send(sink, done, result)
            elif command == "shutdown":
                send(sink, done)
                return
            elif command == "capabilities":
                send(sink, dict(done, metadata=engine.capabilities()))
            elif command in FORMATS:
                file_call(engine, command, header["input"], header["output"])
                send(sink, done)
            else:
                raise ValueError(f"Unknown worker command {command!r}")
        except (BrokenPipeError, EOFError):
            raise
        except Exception as exc:
            send(sink, dict(done, status="error", **failure(exc)))


def capabilities():
    return {
        "version": __version__,
        "transports": [TRANSPORT, "file"],
        "commands": list(FORMATS),
        "requiresCanonicalMeshIndex": True,
        "pseudo3dModes": ["stable", "archive"],
        "defaultPseudo3dNeighbors": 3,
    }


def cli(engine):
    parser = argparse.ArgumentParser(prog="eit-backend-worker")
    parser.add_argument(
        "--mesh",
        choices=("eithost", "v1"),
        help="Use the EitHost 2,650-cell disk and calibrated temporal processing",
    )
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("serve")
    doctor = subs.add_parser("doctor")
    doctor.add_argument("--profile")
    doctor.add_argument("--format", choices=["json"], default="json")
    for name in FORMATS:
        action = subs.add_parser(name)
        action.add_argument("--input", required=True)
        action.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "doctor" and not args.profile:
        args.profile = (
            "docker-pyeidors-1.5" if args.mesh == "eithost" else "docker-real"
        )
    if args.mesh == "eithost" or getattr(args, "profile", None) in (
        "docker-pyeidors-1.5",
        "cpu-paper",
    ):
        engine.paper = True
    try:
        if args.command == "serve":
            serve(engine)
        elif args.command == "doctor":
            print(json.dumps(engine.doctor(args.profile), allow_nan=False))
        else:
            file_call(engine, args.command, args.input, args.output)
    except BrokenPipeError:
        return 1
    except Exception as exc:
        print(
            "[backend-worker] backend-error-json " + json.dumps(failure(exc)),
            file=sys.stderr,
        )
        return 1
    finally:
        engine.close()
    return 0
