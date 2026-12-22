#!/bin/bash
# fetch_grgs.sh <data dir> [400k|1m|kgp|all] [N ...]: the GRGs of the experiments, from NERSC's public portal
# (https://portal.nersc.gov/cfs/m4341/mikado/grg/{200k,500k}/chrN.merged.igd.final.grg and
# .../mikado/grg/1000genome/<1000 Genomes name>). Checks every file's size, and its SHA-256 where experiments/matched_inputs/README.md section 1 gives one.
#   400k (200,000 individuals = 400,000 haplotypes; chr1-11, chr21) -> <data dir>/chrN.merged.igd.final.grg
#   1m   (500,000 individuals = 1,000,000 haplotypes; chr1-22)      -> <data dir>/500k/chrN.merged.igd.final.grg,
#        plus the link <data dir>/chr1.merged.igd.final_500k.grg (the name the GH200 and matched-input tools use).
#   kgp  (1000 Genomes high coverage, 3,202 individuals = 6,404 haplotypes; chr1-22)
#        -> <data dir>/1000genome/1kGP_high_coverage_Illumina.chrN.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg,
#        plus the links <data dir>/kgp_chrN.grg (the names the GH200 and matched-input tools use).
# N ...: only these chromosomes. 400k needs 12.5 GB, 1m 27.2 GB, kgp 4.9 GB. A file already there with the right size is kept. Nothing about this machine or
# project is sent: a plain GET with curl's default headers.
set -euo pipefail
D=${1:?usage: fetch_grgs.sh <data dir> [400k|1m|kgp|all] [N ...]}; SET=${2:-all}; shift; [[ $# -gt 0 ]] && shift
ONLY=" $* "
pick() { [[ $ONLY == "  " || $ONLY == *" $1 "* ]]; }
B=https://portal.nersc.gov/cfs/m4341/mikado/grg
K=$B/1000genome
kname() { echo "1kGP_high_coverage_Illumina.chr$1.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg"; }
bytes() { case $1 in
  200k:1) echo 1539379644;;
  200k:2) echo 1463993367;;
  200k:3) echo 1218321616;;
  200k:4) echo 1178713231;;
  200k:5) echo 1122834300;;
  200k:6) echo 1059679731;;
  200k:7) echo 1016196335;;
  200k:8) echo 924132194;;
  200k:9) echo 888017283;;
  200k:10) echo 910178037;;
  200k:11) echo 858961935;;
  200k:21) echo 320858701;;
  500k:1) echo 2174737144;;
  500k:2) echo 2054426732;;
  500k:3) echo 1734355163;;
  500k:4) echo 1681428687;;
  500k:5) echo 1599952869;;
  500k:6) echo 1516452106;;
  500k:7) echo 1455871400;;
  500k:8) echo 1330761938;;
  500k:9) echo 1295981370;;
  500k:10) echo 1316210492;;
  500k:11) echo 1252116694;;
  500k:12) echo 1299911219;;
  500k:13) echo 981572886;;
  500k:14) echo 943492414;;
  500k:15) echo 997577474;;
  500k:16) echo 986409929;;
  500k:17) echo 958105874;;
  500k:18) echo 898212251;;
  500k:19) echo 781141415;;
  500k:20) echo 796323380;;
  500k:21) echo 543779838;;
  500k:22) echo 583133948;;
  kgp:1) echo 400145836;;
  kgp:2) echo 410894932;;
  kgp:3) echo 335087167;;
  kgp:4) echo 322717659;;
  kgp:5) echo 303578500;;
  kgp:6) echo 290418424;;
  kgp:7) echo 288416899;;
  kgp:8) echo 260267187;;
  kgp:9) echo 227489664;;
  kgp:10) echo 245445891;;
  kgp:11) echo 231492109;;
  kgp:12) echo 232884564;;
  kgp:13) echo 173925297;;
  kgp:14) echo 160778656;;
  kgp:15) echo 156846193;;
  kgp:16) echo 172442791;;
  kgp:17) echo 156788522;;
  kgp:18) echo 140377482;;
  kgp:19) echo 129311504;;
  kgp:20) echo 121154692;;
  kgp:21) echo 77003895;;
  kgp:22) echo 83605390;;
  *) echo 0;; esac; }
sha() { case $1 in
  200k:21) echo 6b998c5c372155c75f756d1943ae7846b0d7ca8f0f88f8221c20611210bc8fee;;
  200k:1)  echo c585793baf6d31c5683f62c88d04be20ac4233afa6afe07ae01d3236e0c1a5e3;;
  500k:1)  echo 2081e4c4280df35b4acf0f8176f5b6335027f2079820586bf705ec2902029dc2;;
  kgp:1)   echo 34b380c764e98def2452c4bcf74cfec93ee35998f7e2fdcfeff22a47df2ae6fe;;
  kgp:21)  echo eb2eb81cdbd93119f9543bc0ee14c0afec51be8273bcdc2a6546f43815c14797;;
  *) echo "";; esac; }
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {   # key (set:chromosome) URL destination
  local k=$1 u=$2 f=$3 want have
  want=$(bytes "$k")
  if [[ -f $f && $want -gt 0 && $(wc -c < "$f") -eq $want ]]; then echo "$f: present"; else
    curl -fL --retry 3 --progress-bar -o "$f.part" "$u" || { rm -f "$f.part"; echo "$u: download failed" >&2; exit 1; }
    mv "$f.part" "$f"; fi
  have=$(wc -c < "$f" | tr -d ' ')
  [[ $want -eq 0 || $have -eq $want ]] || { echo "$f: $have bytes, expected $want" >&2; exit 1; }
  local h; h=$(sha "$k")
  if [[ -n $h ]]; then [[ $(sha256 "$f") == "$h" ]] || { echo "$f: SHA-256 differs" >&2; exit 1; }; echo "$f: size and SHA-256 OK"
  elif [[ $want -gt 0 ]]; then echo "$f: size OK"; else echo "$f: $have bytes (no recorded size)"; fi
}
mkdir -p "$D"
if [[ $SET == 400k || $SET == all ]]; then
  for c in 1 2 3 4 5 6 7 8 9 10 11 21; do pick $c && get 200k:$c "$B/200k/chr$c.merged.igd.final.grg" "$D/chr$c.merged.igd.final.grg"; done
fi
if [[ $SET == 1m || $SET == all ]]; then
  mkdir -p "$D/500k"
  for c in $(seq 1 22); do pick $c && get 500k:$c "$B/500k/chr$c.merged.igd.final.grg" "$D/500k/chr$c.merged.igd.final.grg"; done
  pick 1 && ln -sf 500k/chr1.merged.igd.final.grg "$D/chr1.merged.igd.final_500k.grg"
fi
if [[ $SET == kgp || $SET == all ]]; then
  mkdir -p "$D/1000genome"
  for c in $(seq 1 22); do pick $c || continue
    get kgp:$c "$K/$(kname $c)" "$D/1000genome/$(kname $c)"; ln -sf "1000genome/$(kname $c)" "$D/kgp_chr$c.grg"; done
fi
