#!/bin/sh
# The manylinux_2_28 x86_64 cp312-abi3 wheel of the nanobind package, from its sdist, inside the PyPA image
# (apptainer, or bwrap on the unpacked image; unprivileged). The host's rustup toolchain (rust-toolchain.toml; its binaries need only glibc 2.17)
# is bound into the container.
#
#   apptainer pull ml228.sif docker://quay.io/pypa/manylinux_2_28_x86_64
#   tools/nanobind_sdist.py <out>
#   tools/nanobind_manylinux.sh ml228.sif <out>/phoskintime_core-*.tar.gz <out> <work dir>
#
# <work dir> gets the Cargo home and target dir. Env: APPTAINER (default apptainer), JOBS (default 8).
set -eu
if [ $# -ne 4 ]; then sed -n '2,11p' "$0"; exit 2; fi
sif=$(realpath "$1"); sdist=$(realpath "$2"); out=$(realpath "$3"); mkdir -p "$4"; work=$(realpath "$4")
tc=$(rustc --print sysroot)
mkdir -p "$work/cargo" "$work/target" "$work/raw"
dist=$(dirname "$sdist")
env="PATH=/tmp/rust/bin:/opt/rh/gcc-toolset-14/root/usr/bin:/usr/local/bin:/usr/bin:/bin CARGO_HOME=$work/cargo CARGO_TARGET_DIR=$work/target CARGO_BUILD_JOBS=${JOBS:-8} HOME=$work SSL_CERT_FILE=/opt/_internal/certs.pem"
if [ -d "$sif" ]; then
    # an unpacked image (unsquashfs of the SIF), where apptainer may not create user namespaces but bwrap may
    set -- bwrap --unshare-all --share-net --die-with-parent --ro-bind "$sif" / --dev /dev --proc /proc --tmpfs /tmp \
        --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind "$tc" /tmp/rust --bind "$work" "$work" \
        --ro-bind "$dist" "$dist" --bind "$out" "$out" --clearenv
    for kv in $env; do set -- "$@" --setenv "${kv%%=*}" "${kv#*=}"; done
else
    set -- "${APPTAINER:-apptainer}" exec --cleanenv --no-home --bind "$tc:/tmp/rust,$work,$dist,$out" \
        --env "$(echo "$env" | tr ' ' ',')" "$sif"
fi
"$@" sh -euc '
        /opt/python/cp312-cp312/bin/pip wheel --no-deps --no-cache-dir "$1" -w "$2/raw"
        auditwheel repair --plat manylinux_2_28_x86_64 "$2"/raw/*.whl -w "$3"
        auditwheel show "$3"/*.whl
    ' sh "$sdist" "$work" "$out"
