#!/usr/bin/env bash
# mk_cslc_x.sh <SDK .sif> <out dir> — EXPERIMENT: a cslc front end that accepts more than 16 memcpy
# channels. Nothing of the SDK is stored in the repo: this derives the front end from the one inside the container.
#
# Why: on the CS-3 the host link is limited per memcpy channel (0.45-0.59 GB/s each; 16 channels 7.1 GB/s, linear
# in the number of channel bands a transfer covers: CS-3). The WSE-3 has 62 I/O channels per
# edge and the SDK's own west/east layouts (csl-libs/runtime/layout_*_multi.csl) take up to 60 demux/mux modules;
# the limit of 16 is in the Python front end bin/cslc (max_memcpy_channels, and one fabric color per channel out of
# colors 5..20). The derived front end:
#   * takes the limit from $CSLC_MAX_CH (default 48: 32 and 48 ran on the CS-3, all transfers checked; a 60-channel
#     build with the SDK's band split (47 rows, then 59 bands of 12) did not finish and was cancelled after 5 min.
#     48 channels already reach the host's 100 GbE, so 60 was not retried);
#   * gives channel j the color 5 + (j mod 16): neighbouring channels differ, a color repeats every 16 bands;
#   * $CSLC_BANDS="h0,h1,..." (optional; ':' works too) sets the band heights by hand (default: the front end's own
#     split). streambench/compile_sb.py sets it from its --bands (an even split by default above 16 channels).
# Whether the host runtime and the system accept such a build is what the experiment tests (simulator, then the
# CS-3 under launch_wd.sh). It is NOT a supported configuration.
# Output: <out dir>/cslc_x.py and <out dir>/cslc_x (wrapper: runs it with the container's python).
set -eu
SIF=$(realpath "$1"); OUT=$(realpath "$2"); mkdir -p "$OUT"
BIN=$(apptainer exec "$SIF" bash -c 'dirname "$(readlink -f "$(command -v cslc)")"')
apptainer exec --bind "$OUT" "$SIF" cp "$BIN/cslc" "$OUT/cslc_x.py"
python3 - "$OUT/cslc_x.py" "$BIN" <<'EOF'
import sys
path, real_bin = sys.argv[1], sys.argv[2]
s = open(path).read()


def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, f"front end changed: {old!r} not found"
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)


sub("max_memcpy_channels = 16", "max_memcpy_channels = int(os.environ.get('CSLC_MAX_CH', '48'))")
sub('driver_path = Path(__file__).parent / "cslc-driver"', f'driver_path = Path("{real_bin}") / "cslc-driver"')
sub("west_fabric_colors = list(range(5, num_colors))", "west_fabric_colors = [5 + (j % 16) for j in range(64)]")
sub("east_fabric_colors = list(range(5, num_colors))", "east_fabric_colors = [5 + (j % 16) for j in range(64)]")
# band heights by hand: one list for both sides
sub("  max_channel_height = max(normal_channel_height, first_channel_height)",
    "  band_h = [first_channel_height] + [normal_channel_height] * (n_channels - 1)\n"
    "  if os.environ.get('CSLC_BANDS'):\n"
    "    band_h = [int(v) for v in os.environ['CSLC_BANDS'].replace(':', ',').split(',')]\n"
    "    assert len(band_h) == n_channels and sum(band_h) == kernel.h and min(band_h) >= 1, band_h\n"
    "  max_channel_height = max(band_h)")
sub('args_east.append(f"--params=height_mux_0:{first_channel_height}")', 'args_east.append(f"--params=height_mux_0:{band_h[0]}")')
sub('args_east.append(f"--params=height_mux_{j}:{normal_channel_height}")', 'args_east.append(f"--params=height_mux_{j}:{band_h[j]}")')
sub('args_west.append(f"--params=height_demux_0:{first_channel_height}")', 'args_west.append(f"--params=height_demux_0:{band_h[0]}")')
sub('args_west.append(f"--params=height_demux_{j}:{normal_channel_height}")', 'args_west.append(f"--params=height_demux_{j}:{band_h[j]}")')
open(path, "w").write(s)
EOF
cat > "$OUT/cslc_x" <<EOF
#!/bin/bash
exec apptainer exec ${CSLC_BIND:+--bind $CSLC_BIND} --pwd "\$PWD" --env CSLC_MAX_CH="\${CSLC_MAX_CH:-48}" --env CSLC_BANDS="\${CSLC_BANDS:-}" $SIF python3 $OUT/cslc_x.py "\$@"
EOF
chmod +x "$OUT/cslc_x"
echo "derived front end: $OUT/cslc_x (limit \$CSLC_MAX_CH, default 48)"
