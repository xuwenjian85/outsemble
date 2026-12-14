#!/usr/bin/env bash
# Build and publish outsemble releases.
#
#   ./release.sh build        clean, build sdist + manylinux wheels, verify
#   ./release.sh check        verify the files already in dist/
#   ./release.sh upload       upload dist/* to PyPI (asks for confirmation)
#   ./release.sh upload-test  upload dist/* to TestPyPI
#
# Environment overrides:
#   OUTSEMBLE_PYENV_ROOT   conda prefix pool       (default /home/xwj/conda-build)
#   OUTSEMBLE_AW_ENV       auditwheel/twine env    (default $OUTSEMBLE_PYENV_ROOT/aw)
#   OUTSEMBLE_PYVERSIONS   interpreters to build   (default "3.10 3.11 3.12 3.13")
#   OUTSEMBLE_MANYLINUX    target platform tag     (default manylinux2014_x86_64)
#   YES=1                  skip the upload confirmation prompt
#
# The build envs are conda prefixes named buildpy310..buildpy313.  Each one
# must contain python, setuptools, wheel, pybind11, OpenBLAS and Armadillo
# headers; the wheel is repaired with auditwheel from the "aw" prefix, which
# also provides twine.  Build artifacts are written to dist/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYENV_ROOT="${OUTSEMBLE_PYENV_ROOT:-/home/xwj/conda-build}"
AW_ENV="${OUTSEMBLE_AW_ENV:-$PYENV_ROOT/aw}"
PYVERSIONS="${OUTSEMBLE_PYVERSIONS:-3.10 3.11 3.12 3.13}"
MANYLINUX="${OUTSEMBLE_MANYLINUX:-manylinux2014_x86_64}"
DIST="$ROOT/dist"
WORK="$ROOT/.release"
SMOKE_VERSION="${OUTSEMBLE_SMOKE_VERSION:-3.11}"

log()  { printf '==> %s\n' "$*"; }
fail() { printf 'release.sh: %s\n' "$*" >&2; exit 1; }

version() {
    sed -n 's/^version = "\([^"]*\)".*/\1/p' "$ROOT/pyproject.toml" | head -n1
}

check_version() {
    local v init
    v="$(version)"
    [ -n "$v" ] || fail "cannot read version from pyproject.toml"
    init="$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' \
        "$ROOT/outsemble/__init__.py" | head -n1)"
    [ "$v" = "$init" ] || fail "version mismatch: pyproject=$v __init__=$init"
    printf '%s\n' "$v"
}

require_env() {
    local dir="$1" what="$2"
    [ -x "$dir/bin/python" ] || fail "$what env not found: $dir"
}

clean() {
    log "cleaning build artifacts"
    rm -rf "$ROOT/build" "$ROOT/outsemble.egg-info" "$WORK"
    mkdir -p "$DIST"
    find "$DIST" -maxdepth 1 -type f \
        \( -name '*.whl' -o -name '*.tar.gz' \) -delete
}

build_sdist() {
    local py="$1"
    log "building sdist"
    if "$py" -c 'import build' >/dev/null 2>&1; then
        "$py" -m build --sdist --outdir "$DIST"
    else
        ( cd "$ROOT" && "$py" setup.py -q sdist --dist-dir "$DIST" )
    fi
}

build_wheel() {
    local ver="$1"
    local env="$PYENV_ROOT/buildpy${ver//./}"
    local raw="$WORK/raw-$ver" rep="$WORK/rep-$ver"
    local py="$env/bin/python"

    require_env "$env" "Python $ver"
    log "building cp${ver//./} wheel ($env)"
    mkdir -p "$raw" "$rep"

    # A stale build/ dir makes setuptools reuse objects from another
    # interpreter, so each version starts from a clean tree.
    rm -rf "$ROOT/build" "$ROOT/outsemble.egg-info"

    ( cd "$ROOT" && \
      PATH="$env/bin:$PATH" \
      CC="$env/bin/x86_64-conda-linux-gnu-gcc" \
      CXX="$env/bin/x86_64-conda-linux-gnu-g++" \
      OUTSEMBLE_PYENV="$env" \
      "$py" -m pip wheel . --no-deps --no-build-isolation -w "$raw" )

    local whl
    whl="$(find "$raw" -name 'outsemble-*.whl' -print -quit)"
    [ -n "$whl" ] || fail "no wheel produced for Python $ver"

    require_env "$AW_ENV" "auditwheel"
    PATH="$AW_ENV/bin:$PATH" "$AW_ENV/bin/auditwheel" repair \
        --plat "$MANYLINUX" -w "$rep" "$whl"
    find "$rep" -name 'outsemble-*.whl' -exec mv -f {} "$DIST/" \;
}

build() {
    local v py
    v="$(check_version)"
    log "outsemble $v"

    clean
    require_env "$PYENV_ROOT/buildpy${SMOKE_VERSION//./}" "Python $SMOKE_VERSION"
    py="$PYENV_ROOT/buildpy${SMOKE_VERSION//./}/bin/python"
    build_sdist "$py"
    for ver in $PYVERSIONS; do
        build_wheel "$ver"
    done
    verify "$v"
    smoke "$v"
}

verify() {
    local v="$1" whl
    log "checking artifacts"
    ls -lh "$DIST"
    find "$DIST" -maxdepth 1 -name "outsemble-$v-*.whl" | grep -q . \
        || fail "no wheels for version $v in dist/"
    grep -q "outsemble-$v.tar.gz" <(ls "$DIST") \
        || fail "sdist missing for version $v"

    for whl in "$DIST"/outsemble-*.whl; do
        local tags
        tags="$(unzip -p "$whl" '*.dist-info/WHEEL' | tr '\n' ' ')"
        case "$whl:$tags" in
            *manylinux2014_x86_64*) : ;;
            *) fail "wheel is not $MANYLINUX: $(basename "$whl")" ;;
        esac
    done
    log "all wheels tagged $MANYLINUX"

    require_env "$AW_ENV" "twine"
    "$AW_ENV/bin/python" -m twine check "$DIST"/outsemble-"$v"*
}

smoke() {
    local v="$1" py whl env
    py="$PYENV_ROOT/buildpy${SMOKE_VERSION//./}/bin/python"
    whl="$(find "$DIST" -name "outsemble-$v-cp${SMOKE_VERSION//./}-*.whl" \
        -print -quit)"
    [ -n "$whl" ] || fail "no cp${SMOKE_VERSION//./} wheel to smoke test"
    [ -n "${SKIP_SMOKE:-}" ] && { log "smoke test skipped"; return; }

    env="$PYENV_ROOT/buildpy${SMOKE_VERSION//./}"
    log "smoke test: building a wheel from the sdist"
    rm -rf "$WORK/sdist"
    mkdir -p "$WORK/sdist"
    tar xzf "$DIST/outsemble-$v.tar.gz" -C "$WORK/sdist"
    ( cd "$WORK/sdist" && \
      PATH="$env/bin:$PATH" \
      CC="$env/bin/x86_64-conda-linux-gnu-gcc" \
      CXX="$env/bin/x86_64-conda-linux-gnu-g++" \
      OUTSEMBLE_PYENV="$env" \
      "$py" -m pip wheel "./outsemble-$v" --no-deps \
          --no-build-isolation -w "$WORK/sdist/out" >/dev/null )
    find "$WORK/sdist/out" -name 'outsemble-*.whl' | grep -q . \
        || fail "sdist did not produce a wheel"

    log "smoke test: install $(basename "$whl") in a clean venv"
    rm -rf "$WORK/smoke"
    "$py" -m venv --system-site-packages "$WORK/smoke"
    "$WORK/smoke/bin/python" -m pip install -q --no-deps \
        --force-reinstall "$whl"

    "$WORK/smoke/bin/python" - "$v" <<'PY'
import os, sys, tempfile
import numpy as np
import pandas as pd
import outsemble
from outsemble.report import build_report

want = sys.argv[1]
assert outsemble.__version__ == want, (outsemble.__version__, want)
with tempfile.TemporaryDirectory() as tmp:
    genes, samples = ["g1", "g2"], ["s1", "s2"]
    pd.DataFrame([[0.9, 0.2], [0.001, 0.5]], index=genes,
                 columns=samples).to_csv(
                     os.path.join(tmp, "run_outsingle_p.tsv"), sep="\t")
    info = build_report([tmp], os.path.join(tmp, "r.html"))
    assert info["events"] == 1, info
    assert os.path.getsize(info["output"]) > 1000
print("smoke ok:", outsemble.__version__)
PY

    "$WORK/smoke/bin/outsemble" info | head -n 3
}

upload() {
    local repo="$1" v confirmed
    v="$(check_version)"
    [ -d "$DIST" ] || fail "dist/ does not exist; run ./release.sh build"
    ls "$DIST"/outsemble-"$v"* >/dev/null 2>&1 \
        || fail "dist/ has no $v artifacts; run ./release.sh build"

    if [ "$repo" = "pypi" ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
        if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
            fail "git working tree is dirty; commit first (or ALLOW_DIRTY=1)"
        fi
    fi

    log "files to upload (outsemble $v -> $repo):"
    ls -lh "$DIST"/outsemble-"$v"*
    if [ "${YES:-0}" != "1" ]; then
        read -r -p "Upload these to $repo? Type 'yes': " confirmed
        [ "$confirmed" = "yes" ] || fail "aborted"
    fi

    require_env "$AW_ENV" "twine"
    local args=(upload)
    [ "$repo" = "testpypi" ] && \
        args+=(--repository-url https://test.pypi.org/legacy/)
    "$AW_ENV/bin/python" -m twine "${args[@]}" "$DIST"/outsemble-"$v"*
    log "uploaded outsemble $v to $repo"
}

case "${1:-build}" in
    build)       build ;;
    check)       verify "$(check_version)"; smoke "$(check_version)" ;;
    upload)      upload pypi ;;
    upload-test) upload testpypi ;;
    *) fail "usage: $0 {build|check|upload|upload-test}" ;;
esac
