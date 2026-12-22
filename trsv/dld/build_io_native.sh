#!/usr/bin/env bash
# build_io_native.sh — io_native.so next to dld_io.py (threaded host pack / unpack; see io_native.c). Build it on
# the usernode: its glibc (2.28) is older than the worker container's, so the same file loads there. launch_dld.py
# stages it when it exists; without it dld_io.py uses numpy.
set -eu
SD=$(cd "$(dirname "$0")" && pwd)
# to a temporary name, then renamed: a launcher that is staging the file never sees a half-written library
${CC:-cc} -O3 -shared -fPIC -pthread -o "$SD/io_native.so.tmp$$" "$SD/io_native.c"
mv -f "$SD/io_native.so.tmp$$" "$SD/io_native.so"
echo "built $SD/io_native.so"
