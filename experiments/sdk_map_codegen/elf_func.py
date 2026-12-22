"""elf_func.py <function> <elf>...: print the 32-bit instruction words of a function in WSE ELF files. No WSE
disassembler ships in the SDK 2.10.1 container (elf2lst needs an llvm-objdump with the Cerebras target), so --loop a:b
names the opcodes of instructions a..b-1 from their high halves, as matched against simulator instruction traces.

  python3 elf_func.py local_spmv --loop 22:34 <1.4.0 build>/out/bin/out_1_0.elf <2.10 build>/out/bin/out_1_0.elf
"""
import argparse
import struct

OPS = {0x696a: "FMOV32", 0x65b0: "SLL16", 0x6580: "SAR16", 0x6540: "ADD16", 0x65a0: "SLR16", 0x6444: "FADDS"}


def func_bytes(path, name):
    b = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, _ = struct.unpack_from("<HHH", b, 0x3a)
    # (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize)
    sh = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    symtab = next(s for s in sh if s[1] == 2)
    strtab = sh[symtab[6]]
    for i in range(symtab[5] // 24):
        st_name, _, _, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", b, symtab[4] + i * 24)
        s = b[strtab[4] + st_name:]
        if s[:s.index(0)].decode() == name:
            sec = sh[st_shndx]
            off = sec[4] + st_value - sec[3]
            return st_value, b[off:off + st_size]
    raise KeyError(f"{name} not in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("function")
    ap.add_argument("elf", nargs="+")
    ap.add_argument("--loop", default=None, help="a:b instruction range to name")
    a = ap.parse_args()
    for p in a.elf:
        addr, code = func_bytes(p, a.function)
        ins = [(int.from_bytes(code[i + 2:i + 4], "little"), int.from_bytes(code[i:i + 2], "little"))
               for i in range(0, len(code), 4)]
        print(f"{p}: {a.function} at {addr:#x}, {len(code)} B, {len(ins)} instructions")
        print("   ", " ".join(f"{h:04x}:{lo:04x}" for h, lo in ins))
        if a.loop:
            lo_i, hi_i = (int(x) for x in a.loop.split(":"))
            print("    loop:", " ".join(OPS.get(h, f"{h:04x}") for h, _ in ins[lo_i:hi_i]))
            print("    low :", " ".join(f"{lo:04x}" for _, lo in ins[lo_i:hi_i]))


if __name__ == "__main__":
    main()
