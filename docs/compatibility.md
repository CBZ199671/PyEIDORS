# EitHost and PyEIDORS compatibility

[中文](compatibility.zh-CN.md)

## Select the installed combination

| Installation | Entry point | Requirements |
|---|---|---|
| Current EitHost with PyEIDORS 1.5 Windows CPU | Help → PyEIDORS guide → Select backend folder | Point to the extracted folder containing `pyeidors.backend.json`. Direct folder selection defaults to CPU. No separate launcher or system Python is needed. |
| Current EitHost with the 1.5 image bundle | Real-time imaging → PyEIDORS → physical runtime → `docker-pyeidors-1.5` | Start Docker Desktop in Linux containers mode. The first use imports the image. The bundle also supports native CPU. |
| Earlier EitHost with WSL worker support | PyEIDORS.exe → Connect EitHost → Older EitHost versions (WSL2) | Set up WSL2 and Docker, then use the launcher to start EitHost. Existing WSL CPU environments can be selected directly. |
| WSL or Nix backend with a compatible manifest | Select the installation under the correct distribution | Keep its original commands, dependencies and device environment. The measurement protocol and mesh must still match. |
| Original development image only | Keep the classic research environment or use compatibility scripts in the 1.5 project | The image alone lacks the Windows manifest and worker entry point. |
| New Windows worker | Select its extracted folder, run the declared default profile and pass self-test | Protocol 1 is described below. A temporary adapter to the 1.5 CPU solver passed end-to-end exchange. Each future implementation still needs separate evaluation. |

Product and protocol version numbers are independent. Look for the Windows CPU entry in the host rather than inferring support from its version string. The older public EitHost.Core baseline used for testing is `f16d38c`. Hosts predating worker support need an upgrade. Stop acquisition before switching. Select only a trusted package because EitHost will start its worker.

**Recovery.** Keep the old package and data. EitHost saves a new Windows selection after self-test. To roll back, reselect the old folder and profile. For archived experiments restore the matching mesh, profile and precision. Never pair arrays by index if cell order differs.

## Contract for native Windows packages

The following is an example for future implementations. Existing 1.5 Windows packages retain the `pyeidors-1.5-win64` runtime, embedded CPython and original profiles. Do not relabel a 1.5 package. A new native worker must live at `runtime/win64/pyeidors-worker.exe`. Its path and Windows commands are fixed by the host.

```json
{
  "eitHostProtocol": 1,
  "defaultProfile": "example-cpu",
  "requiresCanonicalMeshIndex": true,
  "profiles": {
    "example-cpu": {
      "displayName": "Example CPU",
      "windowsRuntime": "pyeidors-worker-v1",
      "requiresGpu": false,
      "requiresAmgx": false,
      "scalar": "real",
      "precision": "float64"
    }
  }
}
```

- `eitHostProtocol` is an integer major version. Legacy manifests may omit it. Protocol 1 allows additive optional fields. An unsupported major, invalid default or missing required capability stops the selection. An absent version alone cannot add new runtime support.
- Use 1–80 ASCII characters for a new native profile. Start with a letter or digit. Additional characters may include periods, hyphens and underscores. Avoid `custom`, `windows-pyeidors-1.5` and old package profile names.
- A native-only Windows worker may omit `workerLaunchCommand`. A separate WSL manifest needs a valid WSL command. Older clients can use only runtimes they already understand.
- A profile with `requiresGpu` must confirm a ready GPU. `requiresAmgx` implies `requiresGpu`. The backend must check its devices, dependencies and drivers. If unavailable, return a nonzero exit code and explain the failure on standard error. Let the user select a CPU profile.
- If `requiresCanonicalMeshIndex` is true, supply canonical indices in actual results. Topology, channel order and precision must match the workflow. Complex profiles declare `scalar="complex"` with `precision="complex64"` or `"complex128"`.

### Fixed commands

The working directory is the package root. The host passes separate arguments to the executable. All three examples use the same profile.

```text
runtime\win64\pyeidors-worker.exe doctor --profile example-cpu
runtime\win64\pyeidors-worker.exe serve --profile example-cpu
runtime\win64\pyeidors-worker.exe reconstruct --profile example-cpu --input request.json --output result.h5
```

On success the self-test exits with code 0 and writes exactly one JSON object to standard output. The host checks the profile, zero response, protocol, transport and three imaging operations. GPU profiles must also report `"device":"gpu"`. Existing 1.5 profiles keep their original checks. Both 2,650-cell profiles must also report 1,398 nodes.

```json
{
  "status": "ok", "profile": "example-cpu", "zero_control": true,
  "eitHostProtocol": 1, "device": "cpu",
  "transports": ["memory_hdf5_v1"],
  "commands": ["reconstruct", "reconstruct_sequence", "pseudo3d_kriging"]
}
```

### Persistent communication

Keep standard input and output open during `serve`. Each message starts with one UTF-8 JSON line and includes `id` and `command`. Answer `capabilities` with `metadata.transports` and `metadata.commands`. In-memory requests include `transport`, `payload_format` and `payload_bytes`, followed by exactly that many bytes. A frame or sequence uses JSON input. Two-plane Kriging uses HDF5. The successful reply has the same `id`, `type="done"` and `status="ok"`. Calculation replies carry HDF5.

**Flush each complete message immediately, including the header-only capabilities response.** Forwarding adapters must flush writes in both directions. Log only to standard error. Acknowledge `shutdown` and exit. The 1.5 worker limits headers to 64 KiB and each payload to 256 MiB.

The one-shot developer CLI `python -m pyeidors.api` serves a different purpose. See `src/pyeidors/eithost/wire.py`, `request.py`, `engine.py` and the EitHost.Core readers and writers for the persistent protocol. A successful self-test alone cannot establish correct imaging interoperability.

### Minimum release checks

1. Select a package with a clean configuration. Restart and confirm the saved path and profile. Try an incompatible major and ensure the selection is preserved.
2. Check zero difference, single-frame and weighted sequence results. Reset state when changing references. Verify units, signs, nodes, ordering and cell fields.
3. Check both end planes and interpolation variance. Save and reopen an HDF5 archive. Repeat on each supported device.
4. Record the actual backend, precision, cold and warm startup, end-to-end latency and memory. The current EitHost two-plane path produces pseudo-3D. The standalone 3D API has its own volume mesh.
