#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# --allow-random-input is seeded from a fixed constant, so the serial run is the
# reference for the threaded one on the same binary and platform.
$TRACT_RUN . run --allow-random-input --save-outputs ref.npz

# As in parallel-ops: the parallel leg needs a multithread-mm TRACT_RUN.
if $TRACT_RUN --threads 2 . dump -q >/dev/null 2>&1; then
    $TRACT_RUN --threads 4 --threading-threshold 0 . run --allow-random-input \
        --assert-output-bundle ref.npz --approx exact
else
    echo "WARNING: TRACT_RUN has no multithread-mm; parallel bit-identity leg NOT run." >&2
fi

rm -f ref.npz
