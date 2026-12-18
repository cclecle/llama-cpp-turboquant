#!/usr/bin/env python3
# gqa-census.py <ini>... : per preset model, print Q heads, K/V heads, GQA ratio and head size (to see where FA tile rules differ)
# reads the GGUF header only, no numpy needed
import re
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_kv(path):
    out = {}
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def rstr():
            return f.read(rd("Q")).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("I"), rd("Q")
                if et in SCALAR and n > 4096:
                    f.seek(n * struct.calcsize(SCALAR[et]), 1)
                    return None
                return [rval(et) for _ in range(n)]
            return rd(SCALAR[t])

        assert f.read(4) == b"GGUF"
        rd("I")
        rd("Q")
        n_kv = rd("Q")
        for _ in range(n_kv):
            k = rstr()
            out[k] = rval(rd("I"))
    return out


seen = set()
for ini in sys.argv[1:]:
    for m in re.finditer(r"^\s*model\s*=\s*(\S+)", open(ini).read(), re.M):
        path = m.group(1)
        if path in seen:
            continue
        seen.add(path)
        try:
            kv = read_kv(path)
        except Exception as e:  # noqa: BLE001
            print(f"{ini}\t{path}\terror {e}")
            continue
        arch = kv["general.architecture"]
        nh = kv.get(f"{arch}.attention.head_count")
        nkv = kv.get(f"{arch}.attention.head_count_kv")
        dk = kv.get(f"{arch}.attention.key_length")
        nkvs = sorted(set(nkv)) if isinstance(nkv, list) else [nkv]
        nhs = sorted(set(nh)) if isinstance(nh, list) else [nh]
        ratios = sorted({h // k for h in nhs for k in nkvs if h and k})
        print(f"{ini}\t{path.split('/')[-1]}\t{arch}\tnh={nhs}\tnkv={nkvs}\tgqa={ratios}\tdk={dk}")
