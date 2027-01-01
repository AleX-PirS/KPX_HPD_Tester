#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")/../.."
exec python3 -m mgpd_direct demo "$@"
