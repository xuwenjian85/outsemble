# Releasing outsemble

`release.sh` builds, verifies and uploads everything. The build environments
already exist on this machine as conda prefixes:

| Path | Purpose |
|---|---|
| `/home/xwj/conda-build/buildpy310` … `buildpy313` | interpreter + OpenBLAS + Armadillo + pybind11 per CPython version |
| `/home/xwj/conda-build/aw` | `auditwheel` (+ `patchelf`) and `twine` |

## Build

```bash
cd /home/xwj/testjob/outsemble
./release.sh build
```

This cleans `build/` and the previous `dist/` files, builds

* `dist/outsemble-<ver>.tar.gz` (sdist with the full C/C++ sources), and
* `dist/outsemble-<ver>-cp{310,311,312,313}-cp{...}-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`

then runs `twine check`, rebuilds a wheel from the sdist, installs the cp311
wheel into a throw-away venv and checks `outsemble info` plus a report build.

`requires-python` is `>=3.10`, matching the published wheel range.

## Verify only

```bash
./release.sh check
```

## Upload

```bash
./release.sh upload-test   # TestPyPI, needs a [testpypi] ~/.pypirc entry
./release.sh upload        # PyPI; asks for confirmation
```

`upload` refuses a dirty git tree so the published source always matches a
commit; override with `ALLOW_DIRTY=1`, skip the prompt with `YES=1`.
Credentials come from `~/.pypirc` or `TWINE_USERNAME`/`TWINE_PASSWORD`
(for PyPI a token: username `__token__`).

## Version bump

`pyproject.toml` and `outsemble/__init__.py` must carry the same version;
`release.sh` aborts otherwise. Update the example wheel name in `README.md`
too, commit, then build.
