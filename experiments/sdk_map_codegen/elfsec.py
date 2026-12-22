#!/usr/bin/env python3
"""elfsec.py <dirA> <dirB>: compare the SHF_ALLOC (loadable) sections of every ELF under bin/ of two cslc outputs."""
import hashlib, os, struct, sys
def secs(p):
    b = open(p, 'rb').read(); c = b[4]; e = '<' if b[5] == 1 else '>'
    if c == 1: shoff, = struct.unpack_from(e+'I', b, 0x20); shentsize, shnum, shstrndx = struct.unpack_from(e+'HHH', b, 0x2E)
    else:      shoff, = struct.unpack_from(e+'Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from(e+'HHH', b, 0x3A)
    hs = []
    for i in range(shnum):
        o = shoff + i*shentsize
        if c == 1: name, typ, flags, addr, off, size = struct.unpack_from(e+'IIIIII', b, o)
        else:      name, typ, flags, addr, off, size = struct.unpack_from(e+'IIQQQQ', b, o)
        hs.append((name, typ, flags, addr, off, size))
    so = hs[shstrndx][4]
    out = {}
    for name, typ, flags, addr, off, size in hs:
        n = b[so+name:b.index(b'\0', so+name)].decode()
        if flags & 2:
            data = b'' if typ == 8 else b[off:off+size]   # NOBITS: size only
            out[n] = (addr, size, hashlib.sha256(data).hexdigest()[:16])
    return out
A, B = sys.argv[1], sys.argv[2]
fa = sorted(f for f in os.listdir(os.path.join(A, 'bin')) if f.endswith('.elf'))
fb = sorted(f for f in os.listdir(os.path.join(B, 'bin')) if f.endswith('.elf'))
same = diff = 0
if fa != fb: print(f"ELF file sets differ: {len(fa)} vs {len(fb)}"); diff += 1
for f in sorted(set(fa) & set(fb)):
    sa, sb = secs(os.path.join(A, 'bin', f)), secs(os.path.join(B, 'bin', f))
    if sa == sb: same += 1
    else:
        diff += 1
        if diff <= 3:
            for k in sorted(set(sa) | set(sb)):
                if sa.get(k) != sb.get(k): print(f"  {f} {k}: {sa.get(k)} vs {sb.get(k)}")
print(f"ELFS {len(fa)} / {len(fb)}: loadable sections identical in {same}, different in {diff}")
