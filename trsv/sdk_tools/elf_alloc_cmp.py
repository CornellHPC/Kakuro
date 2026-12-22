#!/usr/bin/env python3
"""elf_alloc_cmp.py <out_a> <out_b> — do two cslc outputs hold the same code? Compares every allocatable ELF section
(readelf -SW flag A: .text, .data*, .task_table, .fabric_routes, ...) byte for byte, file by file. Debug sections
(.debug_*, .pe_debug_info, .symtab) are ignored: they carry build paths. objcopy cannot rewrite WSE ELFs, so this
reads sections in place. Used for appliance cbcore 2.10.0 vs usernode container 2.10.1, chr21 DLD: NONE differ."""
import os, re, subprocess, sys, collections
a, b = sys.argv[1], sys.argv[2]
def secs(p):
    out = subprocess.run(["readelf", "-SW", p], capture_output=True, text=True).stdout
    S = {}
    for line in out.splitlines():
        m = re.match(r"\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s*(.*)$", line)
        if m and m.group(2) != "NULL":
            name, typ, addr, off, size = m.group(2), m.group(3), m.group(4), int(m.group(5), 16), int(m.group(6), 16)
            flg = m.group(8).split()[0] if m.group(8).split() and not m.group(8).split()[0].isdigit() else ""
            S[name] = (typ, addr, off, size, flg)
    return S
n_alloc_diff = 0; nfiles = 0; allocn = collections.Counter(); diffn = collections.Counter()
for root, _, fs in os.walk(a):
    for f in fs:
        if not f.endswith(".elf"):
            continue
        pa = os.path.join(root, f); pb = os.path.join(b, os.path.relpath(pa, a)); nfiles += 1
        sa, sb = secs(pa), secs(pb); da, db = open(pa, "rb").read(), open(pb, "rb").read()
        for s, (typ, addr, off, size, flg) in sa.items():
            if "A" not in flg:
                continue
            allocn[s] += 1
            tb = sb.get(s)
            if tb is None or tb[1] != addr or tb[3] != size:
                diffn[s + " (addr/size)"] += 1; continue
            if typ != "NOBITS" and da[off:off + size] != db[tb[2]:tb[2] + size]:
                diffn[s] += 1
print(f"ELFs {nfiles}; allocatable sections checked {sum(allocn.values())} ({len(allocn)} names: {' '.join(sorted(allocn))[:400]})")
print("allocatable sections that differ:", dict(diffn) if diffn else "NONE")
