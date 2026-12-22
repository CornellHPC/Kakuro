#!/bin/bash
# fetch_ss.sh <dest dir> [name ...] — SuiteSparse matrices of the "beyond GRGs" study, from the public collection only
# (https://suitesparse-collection-website.herokuapp.com/MM/<group>/<name>.tar.gz; the site answers with a 301 to its
# own file store). Each matrix goes into its own new directory <dest>/<name>/; the archive is untrusted data and is
# only read by mm2npz.py under python3 -I (tarfile.extractfile of the one .mtx member + scipy.io.mmread).
# Nothing about this machine or project is sent: a plain GET with curl's default headers.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=$1; shift
NAMES=("$@"); [ ${#NAMES[@]} -gt 0 ] || NAMES=(parabolic_fem apache2 ecology2 thermal2 G3_circuit)
group() { case $1 in
  parabolic_fem) echo Wissgott;; apache2) echo GHS_psdef;; ecology2) echo McRae;; thermal2) echo Schmid;;
  G3_circuit) echo AMD;; *) echo "unknown matrix $1" >&2; exit 1;; esac; }
mkdir -p "$DEST"
for n in "${NAMES[@]}"; do
  g=$(group "$n"); d="$DEST/$n"
  if [ -s "$d/$n.npz" ]; then echo "$n: have $d/$n.npz"; continue; fi
  mkdir -p "$d"
  url="https://suitesparse-collection-website.herokuapp.com/MM/$g/$n.tar.gz"
  curl -fsSL --proto '=https' --proto-redir '=https' --max-time 900 -o "$d/$n.tar.gz" "$url"
  python3 -I "$HERE/mm2npz.py" "$d/$n.tar.gz" "$n" "$d/$n.npz"
done
