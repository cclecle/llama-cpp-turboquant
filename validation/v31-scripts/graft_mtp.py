"""Update the MTP layer inside downloaded unsloth/Qwen4-35B-A3B-GGUF files in place (downloads only the MTP bytes).
usage: python graft_mtp.py FILE.gguf [FILE.gguf ...]"""
import hashlib, os, shutil, struct, sys, tempfile
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers, get_session

REPO, OLD, CH = "unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", 64 << 20
FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def header(b):
    def skip(p, t):
        if t in FIX: return p + FIX[t]
        if t == 8: return p + 8 + struct.unpack_from("<Q", b, p)[0]
        et, n = struct.unpack_from("<IQ", b, p); p += 12
        if et in FIX: return p + n * FIX[et]
        for _ in range(n): p = skip(p, et)
        return p
    _, nt, nkv = struct.unpack_from("<IQQ", b, 4); p, align, offs = 24, 32, []
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]; key = b[p + 8:p + 8 + kl]; t = struct.unpack_from("<I", b, p + 8 + kl)[0]; p += 12 + kl
        if key == b"general.alignment": align = struct.unpack_from("<I", b, p)[0]
        p = skip(p, t)
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]; name = b[p + 8:p + 8 + nl]; p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]; p += 8 + 8 * nd
        offs.append((struct.unpack_from("<Q", b, p)[0], name.startswith(b"blk.40."))); p += 8
    offs.sort(); mtp = [i for i, (_, m) in enumerate(offs) if m]; data = p + (-p) % align
    return p, data + offs[mtp[0]][0], (data + offs[mtp[-1] + 1][0] if mtp[-1] + 1 < len(offs) else None)


def fetch(path, a, b, out):
    s, n = get_session(), 0
    h = {**build_hf_headers(), "Range": f"bytes={a}-{b - 1}", "Accept-Encoding": "identity"}
    if callable(getattr(s, "stream", None)): r, it = s.stream("GET", hf_hub_url(REPO, path), headers=h, follow_redirects=True), "iter_raw"  # httpx
    else: r, it = s.get(hf_hub_url(REPO, path), headers=h, stream=True), "iter_content"  # requests
    with r as r:
        r.raise_for_status()
        if r.status_code != 206: sys.exit(f"{path}: server ignored the byte range (HTTP {r.status_code})")
        for c in getattr(r, it)(CH): out.write(c); n += len(c)
    if n != b - a: sys.exit(f"{path}: expected {b - a} bytes, got {n}")


for f in sys.argv[1:]:
    f = os.path.realpath(f); api = HfApi(); size = os.path.getsize(f)
    rp = next(x for x in api.list_repo_files(REPO) if os.path.basename(x) == os.path.basename(f))
    old, new = (api.get_paths_info(REPO, [rp], revision=r, expand=True)[0].lfs.sha256 for r in (OLD, "main"))
    if old == new: print(f"{rp}: no MTP update published for this file yet"); continue
    head = open(f, "rb").read(CH); hend, lo, hi = header(head); hi = hi or size
    with tempfile.TemporaryFile(dir=os.path.dirname(f)) as t:
        fetch(rp, 0, hend, t); t.seek(0)
        if t.read() != head[:hend]: sys.exit(f"{rp}: header differs from Hugging Face, re-download this file")
        t.seek(0); t.truncate(); fetch(rp, lo, hi, t); t.seek(0)
        ho, hn, hm = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        with open(f, "rb") as fh:
            for a, b, mtp in ((0, lo, 0), (lo, hi, 1), (hi, size, 0)):
                while a < b:
                    c = fh.read(min(CH, b - a)); ho.update(c); d = t.read(len(c)) if mtp else c; hn.update(d); a += len(c)
                    if mtp: hm.update(d)
        if ho.hexdigest() == new: print(f"{rp}: already up to date"); continue
        if ho.hexdigest() != old or hn.hexdigest() != new: sys.exit(f"{rp}: sha256 check failed, file not modified")
        t.seek(0)
        with open(f, "r+b") as fh:
            fh.seek(lo); shutil.copyfileobj(t, fh, CH); fh.flush(); os.fsync(fh.fileno())
    with open(f, "rb") as fh:
        fh.seek(lo); h = hashlib.sha256()
        while fh.tell() < hi: h.update(fh.read(min(CH, hi - fh.tell())))
    assert h.digest() == hm.digest(), f"{rp}: read-back check failed"
    print(f"{rp}: MTP updated ({(hi - lo) / 1e9:.2f} GB written), sha256 {new}")
