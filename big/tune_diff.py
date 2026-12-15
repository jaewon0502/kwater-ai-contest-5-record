"""Read, label and diff exllamav3 1.6.7 coop autotune caches (coop_autotune_v1.bin). CPU only, numpy-free.

    python tune_diff.py A.bin [B.bin ...]

File format (exllamav3_ext/quant/coop_autotune.cu:42-58, 182-211): 16-byte header
(magic 'EX3ATUNE', u32 format=1, u32 record_size=32), then records
(u64 salted hash, i32 tag=shape_idx, i32 block_dim, i32 num_sms, i32 concurrency, u32, u32).
Embedded second headers (two first writers) are skipped as the loader does; last record per hash wins.

Labels: the dense-GEMM key is gemm_autotune_hash (exl3_gemm.cu:57-89) over
(half_k, m bucket, k, n, K, c_fp32, device, cc, num_sms, cb) salted with COOP_AUTOTUNE_VERSION=4
(coop_autotune.cu:27, 76-81). Brute-forced over this model's 8 EXL3 shapes (quantization_config.json),
m buckets 2..64, c_fp32 0/1, cc class 1-5 (L4 = 3, exl3_devctx.cu:44-50), num_sms 58, cb 2 (mul1), device 0.
"""
import struct
import sys

MASK = (1 << 64) - 1
PRIME = 1099511628211
SHAPES = {  # (k, n, K): modules
    (5120, 248320, 6): "lm_head",
    (5120, 10240, 4): "gdn.in_proj_qkv",
    (5120, 6144, 4): "gdn.in_proj_z",
    (6144, 5120, 4): "gdn.out_proj|attn.o_proj",
    (17408, 5120, 4): "mlp.down",
    (5120, 17408, 4): "mlp.gate|up",
    (5120, 1024, 4): "attn.k|v",
    (5120, 12288, 4): "attn.q(+gate)",
}
BUCKETS = (2, 4, 8, 16, 32, 48, 64)


def fnv(values):
    h = 1469598103934665603
    for v in values:
        h ^= v & MASK
        h = (h * PRIME) & MASK
    return h


def salted(h):
    h ^= 4
    return (h * PRIME) & MASK


def label_table(num_sms=58, device=0):
    table = {}
    for (k, n, K), name in SHAPES.items():
        for m in BUCKETS:
            for c32 in (0, 1):
                for cc in (1, 2, 3, 4, 5):          # DevCtx class (exl3_devctx.cuh:28-32), L4 = CC_ADA 3
                    for half_k in (0, 1):
                        h = salted(fnv([half_k, m, k, n, K, c32, device, cc, num_sms, 2]))
                        table[h] = f"{name} k{k} n{n} K{K} m{m}{' fp32' if c32 else ''}{' halfk' if half_k else ''} cc{cc}"
    return table


def read(path):
    data = open(path, "rb").read()
    if data[:8] != b"EX3ATUNE":
        raise ValueError(f"{path}: bad magic")
    fmt, size = struct.unpack_from("<II", data, 8)
    records, pos = {}, 16
    while pos + size <= len(data):
        chunk = data[pos:pos + size]
        if chunk[:8] == b"EX3ATUNE":
            pos += 16
            continue
        h, tag, block, sms, conc = struct.unpack_from("<QiiiI", chunk, 0)
        records[h] = (tag, block, sms, conc)
        pos += size
    return records


def main(paths):
    table = label_table()
    files = [read(p) for p in paths]
    keys = sorted(set().union(*files), key=lambda h: table.get(h, "~" + hex(h)))
    differ = 0
    for h in keys:
        vals = [f.get(h) for f in files]
        same = len(set(vals)) == 1
        differ += not same
        mark = "  " if same else "!="
        print(f"{mark} {table.get(h, hex(h)):60s} " + " | ".join("-" if v is None else f"shape{v[0]} sms{v[2]}" for v in vals))
    print(f"records per file {[len(f) for f in files]}, keys {len(keys)}, differing {differ}, "
          f"unlabeled {sum(h not in table for h in keys)}")


if __name__ == "__main__":
    main(sys.argv[1:])
