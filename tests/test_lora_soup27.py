"""tools/lora_soup27.py on tiny synthetic PEFT adapters with the real key pattern (CPU, float64 references):
T0 identity, T1 A+A exact path bitwise, T2 A+A forced through the truncation, T3 three different members exact,
T4 five members truncated = the Eckart-Young optimum, the refusals, tar input, the meta split rule, the CLI, and the
loaded updates under exllamav3's loader rules (tools/lora_rank_check.probe_diff with a CPU stand-in of LoRA)."""
import json
import math
import sys
import tarfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import lora_rank_check as rc  # noqa: E402
from tools import lora_soup27 as ls  # noqa: E402

TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|"
           r"in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
MODULES = {                                     # module path inside the base model: (in, out)
    "model.language_model.layers.0.linear_attn.in_proj_a": (32, 6),      # out < every rank used: padding
    "model.language_model.layers.0.mlp.down_proj": (40, 24),
    "model.language_model.layers.3.self_attn.q_proj": (24, 48),
}
U_BF16 = 2.0 ** -9                               # unit roundoff of bf16 (8 significant bits, round to nearest)


def key(module, half):
    return f"{ls.ADAPTER_PREFIX}{module}.lora_{half}.weight"


def config(r, alpha, **over):
    c = {"alpha_pattern": {}, "base_model_name_or_path": "/work/models/Qwen3.8-27B", "bias": "none",
         "fan_in_fan_out": False, "inference_mode": True, "lora_alpha": alpha, "lora_bias": False,
         "lora_dropout": 0.05, "modules_to_save": None, "peft_type": "LORA", "r": r, "rank_pattern": {},
         "target_modules": TARGETS, "task_type": "CAUSAL_LM", "use_dora": False, "use_qalora": False,
         "use_rslora": False}
    c.update(over)
    return c


def grid(shape, gen, step):
    """Integers in [-127, 127] times a power of two: exact in bf16 and fp16, and after any power-of-two scaling here."""
    return torch.randint(-127, 128, shape, generator=gen).to(torch.float64) * step


def tensors_for(r, seed, kind="grid", modules=MODULES):
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for module, (n_in, n_out) in modules.items():
        if kind == "grid":
            a, b = grid((r, n_in), gen, 2.0 ** -10), grid((n_out, r), gen, 2.0 ** -12)
        else:
            a = torch.randn(r, n_in, generator=gen, dtype=torch.float64) / math.sqrt(n_in)
            b = torch.randn(n_out, r, generator=gen, dtype=torch.float64) * 1e-2
        out[key(module, "A")], out[key(module, "B")] = a.to(torch.bfloat16), b.to(torch.bfloat16)
    return out


def meta(split="folds_v1_k3_seed42:holdout1", seed=42, **over):
    m = {"format": 1, "epoch": 3, "seed": seed, "split": split, "rows_hash": f"rows-{split}", "n_rows": 695,
         "train_file": "train.jsonl", "prompt_sha256": "p" * 64, "user_text": "synthetic user text",
         "model_fingerprint": "f" * 64, "min_pixels": 131072, "max_pixels": 393216}
    m.update(over)
    return m


def make(root, name, r=16, alpha=32, seed=0, kind="grid", tensors=None, cfg=None, train_meta=None):
    d = Path(root) / name
    d.mkdir(parents=True)
    save_file(tensors if tensors is not None else tensors_for(r, seed, kind), str(d / ls.WEIGHTS),
              metadata={"format": "pt"})
    (d / ls.CONFIG).write_text(json.dumps(cfg if cfg is not None else config(r, alpha)), encoding="utf-8")
    if train_meta is not False:
        (d / ls.META).write_text(json.dumps(train_meta if train_meta is not None else meta()), encoding="utf-8")
    return d


def soup(tmp, sources, name="soup", **kw):
    members = [ls.load_member(s) for s in sources]
    report = ls.write(Path(tmp) / name, members, **kw)
    out = Path(tmp) / name
    return out, load_file(str(out / ls.WEIGHTS)), json.loads((out / ls.CONFIG).read_text()), \
        json.loads((out / ls.META).read_text()), report


def dense(b, a):
    return b.to(torch.float64) @ a.to(torch.float64)


def rel(x, ref):
    return float((x - ref).norm() / ref.norm())


# ------------------------------------------------------------------------------------------------------------ T0, T1

def test_t0_identity_single_member(tmp_path):
    x = make(tmp_path, "x")
    out, t, cfg, m, report = soup(tmp_path, [x])
    src = load_file(str(x / ls.WEIGHTS))
    assert report["path"] == "exact" and report["rank"] == 16 and report["dtype"] == "fp16"
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 16 and cfg["use_rslora"] is False
    assert cfg["target_modules"] == TARGETS and cfg["rank_pattern"] == {} and cfg["alpha_pattern"] == {}
    for module in MODULES:
        a, b = src[key(module, "A")], src[key(module, "B")]
        assert t[key(module, "A")].dtype == torch.float16
        assert torch.equal(t[key(module, "A")].double(), a.double())
        assert torch.equal(t[key(module, "B")].double(), 2.0 * b.double())       # scale 2 moved into B, output scale 1
    assert report["max_err_f64"] == 0.0 and report["max_err_stored"] == 0.0 and report["underflow_to_zero"] == 0
    assert ls.compare(out, x)["max_rel_diff"] < 1e-12
    assert m["split"] == "folds_v1_k3_seed42:holdout1" and m["rows_hash"] == "rows-folds_v1_k3_seed42:holdout1"
    assert m["user_text"] == "synthetic user text" and m["soup"]["members"][0]["weight"] == 1.0


@pytest.mark.parametrize("dtype", ["auto", "bf16"])
def test_t1_a_plus_a_exact_path_bitwise(tmp_path, dtype):
    x = make(tmp_path, "x")
    out, t, cfg, m, report = soup(tmp_path, [x, x], dtype=dtype)
    src = load_file(str(x / ls.WEIGHTS))
    assert report["path"] == "exact" and report["rank"] == 32 and cfg["r"] == 32 and cfg["lora_alpha"] == 32
    assert report["dtype"] == ("fp16" if dtype == "auto" else "bf16")
    for module in MODULES:
        a, b = src[key(module, "A")], src[key(module, "B")]
        a2, b2 = t[key(module, "A")], t[key(module, "B")]
        if dtype == "bf16":                                       # bit for bit in the members' own dtype
            assert torch.equal(a2, torch.cat([a, a], 0)) and torch.equal(b2, torch.cat([b, b], 1))
        assert torch.equal(a2.double(), torch.cat([a, a], 0).double())
        assert torch.equal(b2.double(), torch.cat([b, b], 1).double())
        # lora.md T1: r x r trace formula, ||P - Q||^2 = tr(P'P) + tr(Q'Q) - 2 tr(P'Q), P = B'A' (scale 1), Q = 2 BA
        A, B, A2, B2 = a.double(), b.double(), a2.double(), b2.double()
        s = 2.0
        pp = torch.trace((B2.T @ B2) @ (A2 @ A2.T))
        qq = s * s * torch.trace((B.T @ B) @ (A @ A.T))
        pq = s * torch.trace((B2.T @ B) @ (A @ A2.T))
        assert float(pp + qq - 2 * pq) <= 1e-12 * float(qq)
        v = torch.randn(A.shape[1], 3, dtype=torch.float64)
        assert float((B2 @ (A2 @ v) - s * (B @ (A @ v))).norm()) <= 1e-12 * float((s * (B @ (A @ v))).norm())
    assert report["max_err_f64"] == 0.0 and report["max_err_stored"] == 0.0
    assert m["split"] == "folds_v1_k3_seed42:holdout1" and m["n_rows"] == 695
    assert [r["weight"] for r in m["soup"]["members"]] == [0.5, 0.5]


# ---------------------------------------------------------------------------------------------------------------- T2

def test_t2_truncation_forced_to_16_reproduces_a(tmp_path):
    x = make(tmp_path, "x", kind="normal", seed=3)
    src = load_file(str(x / ls.WEIGHTS))
    _, t64, _, _, rep64 = soup(tmp_path, [x, x], name="s64", max_rank=16, dtype="fp16")
    _, t16, cfg, _, rep = soup(tmp_path, [x, x], name="sbf", max_rank=16, dtype="bf16")
    assert rep["path"] == "truncated" and rep["rank"] == 16 and cfg["r"] == 16 and rep["concat_rank"] == 32
    member = ls.load_member(x)
    for module, (n_in, n_out) in MODULES.items():
        a, b = src[key(module, "A")], src[key(module, "B")]
        target = 2.0 * dense(b, a)
        a64, b64, info = ls.soup_module([a, a], [b, b], [1.0, 1.0], 16)
        assert info["path"] == "truncated" and info["tail"] <= 1e-12
        assert rel(dense(b64, a64), target) <= 1e-6
        assert abs(info["err"] - rel(dense(b64, a64), target)) <= 1e-9
        assert a64.shape == (16, n_in) and b64.shape == (n_out, 16)
        if n_out < 16:                                            # numerical rank 6: zero-padded to the uniform rank
            assert info["kept"] == n_out and not a64[n_out:].any() and not b64[:, n_out:].any()
        # bf16 storage: ||(B+Eb)(A+Ea) - BA|| <= (2u + u^2) ||B|| ||A||, and ||B'|| ||A'|| = sum S (sqrt(S) split)
        s = torch.linalg.svdvals(target)[:16]
        bound = (2 * U_BF16 + U_BF16 ** 2) * float(s.sum()) / float(s.norm())
        stored = rel(dense(t16[key(module, "B")], t16[key(module, "A")]), target)
        assert stored <= bound + 1e-6 and stored <= 2e-2
        assert abs(rep["per_module"][module]["err_stored"] - stored) <= 1e-9
        assert t16[key(module, "A")].shape == (16, n_in)
    assert member["r"] == 16 and rep["max_tail"] <= 1e-12 and rep64["max_err_stored"] < rep["max_err_stored"]


# ---------------------------------------------------------------------------------------------------------------- T3

def test_t3_three_different_members_exact(tmp_path):
    xs = [make(tmp_path, "a", r=4, alpha=8, seed=1, train_meta=meta("folds_v1_k3_seed42:holdout0", seed=1)),
          make(tmp_path, "b", r=8, alpha=8, seed=2, train_meta=meta("folds_v1_k3_seed42:holdout1", seed=2)),
          make(tmp_path, "c", r=16, alpha=32, seed=3, train_meta=meta("folds_v1_k3_seed42:holdout2", seed=3))]
    out, t, cfg, m, report = soup(tmp_path, xs, weights=[1, 1, 2])
    srcs = [load_file(str(x / ls.WEIGHTS)) for x in xs]
    w, s = [0.25, 0.25, 0.5], [2.0, 1.0, 2.0]
    assert report["path"] == "exact" and report["rank"] == 28 and cfg["r"] == cfg["lora_alpha"] == 28
    for module in MODULES:
        a2, b2 = t[key(module, "A")], t[key(module, "B")]
        assert torch.equal(a2.double(), torch.cat([src[key(module, "A")].double() for src in srcs], 0))
        assert torch.equal(b2.double(), torch.cat([wi * si * src[key(module, "B")].double()
                                                   for wi, si, src in zip(w, s, srcs)], 1))
        target = sum(wi * si * dense(src[key(module, "B")], src[key(module, "A")]) for wi, si, src in zip(w, s, srcs))
        assert rel(dense(b2, a2), target) <= 1e-15
    assert report["max_err_f64"] == 0.0 and report["max_err_stored"] == 0.0
    # three folds: the union of their training sets is every photo, so no fold split is claimed
    assert m["split"] == "all" and "rows_hash" not in m and "n_rows" not in m and "train_file" not in m
    assert m["soup"]["split_members"] == [f"folds_v1_k3_seed42:holdout{k}" for k in range(3)]
    assert "seed" in m["soup"]["meta_fields_differing"] and m["prompt_sha256"] == "p" * 64
    assert [r["sha256"] for r in m["soup"]["members"]] == [ls.load_member(x)["sha256"] for x in xs]


# ---------------------------------------------------------------------------------------------------------------- T4

def test_t4_five_members_truncated_is_eckart_young_optimal(tmp_path):
    xs = [make(tmp_path, f"m{i}", r=4, alpha=8, seed=10 + i, kind="normal") for i in range(5)]
    out, t, cfg, m, report = soup(tmp_path, xs, max_rank=8, dtype="bf16")
    assert report["path"] == "truncated" and report["rank"] == 8 and report["concat_rank"] == 20
    members = [ls.load_member(x) for x in xs]
    coefs = [0.2 * 2.0] * 5
    for module in MODULES:
        a_list = [mm["pairs"][module][0] for mm in members]
        b_list = [mm["pairs"][module][1] for mm in members]
        target = sum(c * dense(b, a) for c, a, b in zip(coefs, a_list, b_list))
        u, sv, vh = torch.linalg.svd(target, full_matrices=False)
        best = (u[:, :8] * sv[:8]) @ vh[:8]
        optimum = float(sv[8:].norm() / sv.norm())
        a64, b64, info = ls.soup_module(a_list, b_list, coefs, 8)
        mine = dense(b64, a64)
        assert abs(rel(mine, target) - optimum) <= 1e-10          # no rank-8 matrix is closer (Eckart-Young)
        assert abs(info["tail"] - optimum) <= 1e-10 and abs(info["err"] - optimum) <= 1e-10
        assert float((mine - best).norm() / target.norm()) <= 1e-9
        if MODULES[module][1] < 8:
            assert info["kept"] == MODULES[module][1] and optimum == 0.0
        else:
            assert optimum > 0.05                                 # five independent members: a real tail
        assert abs(report["per_module"][module]["tail"] - optimum) <= 1e-10
        assert t[key(module, "A")].shape[0] == 8 and t[key(module, "B")].shape[1] == 8
    assert m["split"] == "folds_v1_k3_seed42:holdout1"            # every member shares one split


# ----------------------------------------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("over", [{"use_dora": True}, {"rank_pattern": {"q_proj": 8}}, {"alpha_pattern": {"q_proj": 8}},
                                  {"fan_in_fan_out": True}, {"modules_to_save": ["lm_head"]}, {"peft_type": "LOHA"},
                                  {"bias": "all"}, {"lora_bias": True}, {"use_qalora": True}, {"r": 0}])
def test_refuses_unsupported_configs(tmp_path, over):
    d = make(tmp_path, "x", cfg=dict(config(16, 32), **over))
    with pytest.raises(ls.SoupError):
        ls.load_member(d)


def test_refuses_rslora_mismatch_but_soups_matching_rslora(tmp_path):
    a = make(tmp_path, "a", cfg=config(16, 32, use_rslora=True))
    b = make(tmp_path, "b", seed=1)
    with pytest.raises(ls.SoupError, match="use_rslora"):
        ls.check_members([ls.load_member(a), ls.load_member(b)])
    c = make(tmp_path, "c", seed=2, cfg=config(16, 32, use_rslora=True))
    _, t, cfg, _, report = soup(tmp_path, [a, c])
    assert cfg["use_rslora"] is False and report["max_err_stored"] == 0.0
    module = next(iter(MODULES))
    src = load_file(str(a / ls.WEIGHTS))
    assert torch.equal(t[key(module, "B")][:, :16].double(), 0.5 * (32 / 4.0) * src[key(module, "B")].double())


def _edited(tmp_path, name, edit):
    t = tensors_for(16, 5)
    edit(t)
    return make(tmp_path, name, tensors=t)


def _drop_first(t):
    module = next(iter(MODULES))
    del t[key(module, "A")], t[key(module, "B")]


@pytest.mark.parametrize("edit, match", [
    (_drop_first, "key sets differ"),
    (lambda t: t.update({key(next(iter(MODULES)), "A"): torch.zeros(16, 33, dtype=torch.bfloat16)}), "shapes differ"),
])
def test_refuses_differing_key_sets_and_shapes(tmp_path, edit, match):
    a = make(tmp_path, "a")
    b = _edited(tmp_path, "b", edit)
    with pytest.raises(ls.SoupError, match=match):
        ls.check_members([ls.load_member(a), ls.load_member(b)])


@pytest.mark.parametrize("edit, match", [
    (lambda t: t.update({"base_model.model.lm_head.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}), "not a LoRA"),
    (lambda t: t.update({"model.layers.0.mlp.up_proj.lora_A.weight": torch.zeros(16, 4, dtype=torch.bfloat16)}),
     "not a LoRA"),
    (lambda t: t.pop(key(next(iter(MODULES)), "B")), "lacks its lora_B"),
    (lambda t: t.update({key(next(iter(MODULES)), "A"): torch.zeros(8, 32, dtype=torch.bfloat16)}), "config says r=16"),
    (lambda t: t[key(next(iter(MODULES)), "B")].__setitem__((0, 0), float("nan")), "non-finite"),
])
def test_refuses_bad_tensors(tmp_path, edit, match):
    with pytest.raises(ls.SoupError, match=match):
        ls.load_member(_edited(tmp_path, "x", edit))


def test_refuses_other_prompt_unless_allowed(tmp_path):
    a = make(tmp_path, "a")
    b = make(tmp_path, "b", seed=1, train_meta=meta(prompt_sha256="q" * 64))
    with pytest.raises(ls.SoupError, match="prompt_sha256"):
        ls.write(tmp_path / "refused", [ls.load_member(a), ls.load_member(b)])
    assert not (tmp_path / "refused").exists() and not (tmp_path / "refused.partial").exists()
    _, _, _, m, _ = soup(tmp_path, [a, b], allow_meta_mismatch=True)
    assert "prompt_sha256" not in m and "prompt_sha256" in m["soup"]["meta_fields_differing"]


def test_refuses_bad_weights_dtype_and_out(tmp_path):
    x = make(tmp_path, "x")
    members = [ls.load_member(x)] * 2
    for weights in ([1.0], [1.0, -1.0], [1.0, float("nan")]):
        with pytest.raises(ls.SoupError, match="weight"):
            ls.build(members, weights)
    with pytest.raises(ls.SoupError, match="max_rank"):
        ls.build(members, max_rank=0)
    with pytest.raises(ls.SoupError, match="no members"):
        ls.build([])
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "f").write_text("x")
    with pytest.raises(ls.SoupError, match="not an empty folder"):
        ls.write(tmp_path / "busy", members)


def test_fp16_range_check_refuses_in_auto_and_bf16_only_when_asked(tmp_path):
    t = tensors_for(16, 7)
    module = next(iter(MODULES))
    t[key(module, "B")][0, 0] = 32768.0                       # x scale 2 = 65536 > 65504 (exact in bf16)
    big = make(tmp_path, "big", tensors=t)
    members = [ls.load_member(big)]
    with pytest.raises(ls.SoupError, match="fp16"):
        ls.build(members, dtype="fp16")
    with pytest.raises(ls.SoupError, match="exllamav3 would load inf"):   # auto: no bf16 file the runtime turns to inf
        ls.build(members)
    assert torch.tensor(65536.0, dtype=torch.bfloat16).to(torch.float16).isinf()   # why (exllamav3 lora.py:148)
    tensors, _, report = ls.build(members, dtype="bf16")      # the PEFT path, asked for
    assert report["dtype"] == "bf16" and report["dtype_rule"] == "--dtype bf16"
    assert tensors[key(module, "B")].dtype == torch.bfloat16 and float(tensors[key(module, "B")][0, 0]) == 65536.0
    assert report["max_err_stored"] == 0.0


def test_fp16_storage_of_tiny_bf16_values_is_measured(tmp_path):
    t = tensors_for(16, 8)
    module = next(iter(MODULES))
    t[key(module, "B")][0, 0] = 2.0 ** -27                    # bf16 holds it, fp16 flushes 2 * it (2^-26) to zero
    x = make(tmp_path, "x", tensors=t)
    _, _, _, _, report = soup(tmp_path, [x])
    assert report["dtype"] == "fp16" and report["underflow_to_zero"] == 1
    assert 0.0 < report["max_err_stored"] < 1e-6 and report["max_abs_cast_err"] == 2.0 ** -26


# ------------------------------------------------------------------------------------------------- tar, meta, CLI

def test_tar_input_equals_folder_input_and_out_tar(tmp_path):
    x = make(tmp_path, "epoch-3-bf16")
    (x / "README.md").write_text("model card")
    tar = tmp_path / "adapter_e3_bf16.tar"
    with tarfile.open(tar, "w") as t:
        t.add(x, arcname="epoch-3-bf16")
    _, _, _, m1, r1 = soup(tmp_path, [x, x], name="from_dir")
    out_tar = tmp_path / "t" / "soup.tar"
    _, _, _, m2, r2 = soup(tmp_path, [tar, tar], name="from_tar", out_tar=out_tar)
    assert r1["sha256"] == r2["sha256"] and m1["soup"]["members"][0]["sha256"] == m2["soup"]["members"][0]["sha256"]
    assert m2["soup"]["members"][0]["name"] == "adapter_e3_bf16.tar"        # a file name, never a local path
    with tarfile.open(out_tar) as t:
        assert {(m.uname, m.uid) for m in t.getmembers()} == {("root", 0)}
        assert sorted(n for n in t.getnames() if "/" in n) == sorted(
            f"from_tar/{n}" for n in (ls.CONFIG, ls.WEIGHTS, ls.META, ls.REPORT))
    no_config = tmp_path / "no_config.tar"
    with tarfile.open(no_config, "w") as t:
        t.add(x / "README.md", arcname="epoch-3-bf16/README.md")
    with pytest.raises(ls.SoupError, match="expected one"):
        ls.load_member(no_config)


def test_split_union_rules(tmp_path):
    same = [make(tmp_path, "s1", seed=1, train_meta=meta(seed=1)), make(tmp_path, "s2", seed=2, train_meta=meta(seed=2))]
    _, _, _, m, _ = soup(tmp_path, same, name="same")
    assert m["split"] == "folds_v1_k3_seed42:holdout1" and m["rows_hash"] == "rows-folds_v1_k3_seed42:holdout1"
    with_all = [same[0], make(tmp_path, "all", seed=3, train_meta=meta("all"))]
    _, _, _, m, _ = soup(tmp_path, with_all, name="with_all")
    assert m["split"] == "all" and "rows_hash" not in m
    unknown = [same[0], make(tmp_path, "nometa", seed=4, train_meta=False)]
    _, _, _, m, _ = soup(tmp_path, unknown, name="unknown", allow_meta_mismatch=True)
    assert m["split"] == "all" and m["soup"]["split_members"] == ["folds_v1_k3_seed42:holdout1", None]


def test_cli_build_compare_and_refusal(tmp_path, capsys):
    x = make(tmp_path, "x")
    assert ls.main(["--out", str(tmp_path / "cli"), str(x), str(x)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rank"] == 32 and summary["path"] == "exact" and "per_module" not in summary
    report = json.loads((tmp_path / "cli" / ls.REPORT).read_text())
    assert set(report["per_module"]) == set(MODULES) and report["bytes"][ls.WEIGHTS] > 0
    assert ls.main(["--compare", str(tmp_path / "cli"), str(x)]) == 0
    assert json.loads(capsys.readouterr().out)["max_rel_diff"] < 1e-12
    bad = make(tmp_path, "bad", cfg=config(16, 32, use_dora=True))
    assert ls.main(["--out", str(tmp_path / "cli2"), str(bad)]) == 2
    assert "refused" in capsys.readouterr().err and not (tmp_path / "cli2").exists()


# ------------------------------------------------------------------ the loaded updates under exllamav3's loader rules

class _Module:
    def __init__(self):
        self.lora_a_tensors, self.lora_b_tensors = {}, {}


class _LoRA:
    """CPU stand-in of exllamav3 1.6.7 LoRA.from_directory (model/lora.py:88-158, lora.md section 2): scale from r,
    alpha and rslora only; bf16 / fp32 to fp16; transposed to A [in, r], B [r, out]; B *= scale in fp16 if scale != 1."""

    def __init__(self, modules, directory, lora_scaling=1.0):
        cfg = json.loads((Path(directory) / ls.CONFIG).read_text())
        self.lora_r, self.lora_alpha = cfg["r"], float(cfg["lora_alpha"])
        alpha = self.lora_alpha * (math.sqrt(self.lora_r) if cfg.get("use_rslora") else 1.0)
        self.lora_scaling = lora_scaling * alpha / self.lora_r
        self.target_modules = {}
        for k, t in load_file(str(Path(directory) / ls.WEIGHTS)).items():
            half = "lora_A" if ".lora_A." in k else "lora_B"
            path = k.split(f".{half}.")[0].removeprefix("base_model.model.")
            if t.dtype in (torch.bfloat16, torch.float32):
                t = t.to(torch.float16)
            t = t.T.contiguous()
            if half == "lora_B" and self.lora_scaling != 1.0:
                t.mul_(self.lora_scaling)
            target = modules.setdefault(path, _Module())
            (target.lora_a_tensors if half == "lora_A" else target.lora_b_tensors)[self] = t
            self.target_modules[path] = target


def test_loader_view_soup_of_x_and_x_equals_x(tmp_path):
    x = make(tmp_path, "x")
    out, *_ = soup(tmp_path, [x, x])
    modules = {}
    mine, ref = _LoRA(modules, out), _LoRA(modules, x)
    assert mine.lora_scaling == 1.0 and ref.lora_scaling == 2.0
    d = rc.describe(mine)
    assert d["modules"] == len(MODULES) and d["ranks"] == [32] and d["dtypes"] == ["float16"]
    assert d["device_bytes"] == 2 * 32 * sum(i + o for i, o in MODULES.values())
    probe = rc.probe_diff(mine, ref, torch)
    assert probe["compared"] == len(MODULES) and probe["n_missing"] == 0 and probe["max_rel_diff"] < 1e-12
    fewer = dict(list(MODULES.items())[1:])
    other = _LoRA(modules, make(tmp_path, "y", tensors=tensors_for(16, 9, modules=fewer)))
    p2 = rc.probe_diff(mine, other, torch)
    assert p2["n_missing"] == 1 and p2["compared"] == len(fewer) and p2["max_rel_diff"] > 0.1


def test_concat_rank_equal_to_max_rank_takes_the_exact_path(tmp_path):
    """Four r16 members with max_rank 64 (the documented exact case): R == max_rank must not go through the SVD."""
    xs = [make(tmp_path, f"q{i}", r=4, alpha=8, seed=30 + i) for i in range(4)]
    _, t, cfg, _, report = soup(tmp_path, xs, max_rank=16, dtype="fp16")
    assert report["path"] == "exact" and report["rank"] == 16 and report["concat_rank"] == 16 and cfg["r"] == 16
    members = [ls.load_member(x) for x in xs]
    for module in MODULES:
        a_list = [mm["pairs"][module][0] for mm in members]
        b_list = [mm["pairs"][module][1] for mm in members]
        _, _, info = ls.soup_module(a_list, b_list, [0.25 * 2.0] * 4, 16)
        assert info["path"] == "exact" and info["err"] == 0.0


def test_truncation_balances_singular_values_between_a_and_b(tmp_path):
    """sqrt(S) on both sides: row i of A' and column i of B' have the same norm (sqrt of the i-th singular value)."""
    xs = [make(tmp_path, f"t{i}", r=4, alpha=8, seed=50 + i, kind="normal") for i in range(5)]
    members = [ls.load_member(x) for x in xs]
    module = "model.language_model.layers.0.mlp.down_proj"            # out 24 >= 8: every kept direction is real
    a_list = [mm["pairs"][module][0] for mm in members]
    b_list = [mm["pairs"][module][1] for mm in members]
    a64, b64, info = ls.soup_module(a_list, b_list, [0.2 * 2.0] * 5, 8)
    assert info["path"] == "truncated" and info["kept"] == 8
    row = a64.norm(dim=1)
    col = b64.norm(dim=0)
    assert torch.allclose(row, col, rtol=1e-9, atol=1e-12)
    sv = torch.linalg.svdvals(dense(b64, a64))[:8]
    assert torch.allclose(row * col, sv, rtol=1e-9, atol=1e-12)
