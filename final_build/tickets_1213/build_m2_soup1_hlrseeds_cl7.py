"""Build & verify a 12/13 ticket = the 12/12 ticket-2 submission (Public 80.42: soup1 r=96 + hlr2e4_e4, c=0.65, thr x0.95,
caselib v2.4.2) with ONLY the 2nd cascade member (members/m2) replaced by a seed soup of hlr2e4_all epoch-4
(seed 42 = the shipped m2, + seeds 1042 / 2042 trained 12/13 on the J_bon H200 with big/sandbox_hlrseed.sh).
Thresholds, cascade fraction, plan, caselib, J, kNN, code: unchanged (byte-identical to ticket 2).

The soup folder (KW_M2_SOUP_DIR) must hold the lora_soup.py merge output (adapter_config.json, adapter_model.safetensors,
kw_train_meta.json, soup_report.json), README.md, and its tar (KW_M2_SOUP_TAR, arcname epoch-4-bf16) and check json
(KW_M2_SOUP_CHECK, "pass": true). The ticket-2 builder's own audits (shipped hashes, folder check_zip, ZIP <= 20 GB) run.

Usage:
  KW_M2_SOUP_DIR=... KW_M2_SOUP_TAR=... KW_M2_SOUP_CHECK=... KW_M2_TAG=hlr3s32 \
    06_코드/.venv/bin/python -I -B build_m2_soup1_hlrseeds_cl7.py assemble
  (same env) ... build_m2_soup1_hlrseeds_cl7.py pack /Users/jaewon/kw_work_1209/tickets_1213/<zip name printed by assemble>
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

T2 = Path("/Users/jaewon/kw_work_1209/tickets_1212/build_m2_soup1_hlre4_t95_cl7.py")
SOUP_DIR = Path(os.environ["KW_M2_SOUP_DIR"])
SOUP_TAR = Path(os.environ["KW_M2_SOUP_TAR"])
SOUP_CHECK = Path(os.environ["KW_M2_SOUP_CHECK"])
TAG = os.environ.get("KW_M2_TAG", "hlr3s")
LOSS = {42: 0.2136, 1042: 0.2250}           # epoch-4 train loss; 2042 read from the pulled meta when present
META_2042 = Path("/Users/jaewon/kw_work_1209/jbon_1212/out/hlr/kw_train_meta_hlr2e4_s2042.json")

spec = importlib.util.spec_from_file_location("t2build", T2)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
B.OUT_ROOT = Path(os.environ.get("KW_M2_TICKET_ROOT", f"/Users/jaewon/kw_work_1209/tickets_1213/M2_soup1_{TAG}_cl7"))   # env only for the dry run
B.WORK = B.OUT_ROOT / "submission"
B.REPORT_PATH = B.OUT_ROOT / "audit_report.json"
B.ZIP_NAME = f"kwater_27b_M2_soup1_{TAG}_c65_t95_cl7.zip"
B.SRC_M2 = SOUP_DIR
B.RAW_M2_TAR = SOUP_TAR


def soup_facts() -> dict:
    cfg = json.loads((SOUP_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    rep = json.loads((SOUP_DIR / "soup_report.json").read_text(encoding="utf-8"))
    chk = json.loads(SOUP_CHECK.read_text(encoding="utf-8"))
    assert chk.get("pass") is True, f"soup check failed: {SOUP_CHECK}"
    assert int(cfg["r"]) == int(chk["soup_r"]), (cfg["r"], chk["soup_r"])
    seeds = []
    for m in rep["members"]:
        s = int(m["name"].split("_s")[1].split("_")[0])
        seeds.append(s)
    if META_2042.is_file():
        LOSS[2042] = round(float(json.loads(META_2042.read_text(encoding="utf-8"))["train_loss"]), 4)
    return {"r": int(cfg["r"]), "alpha": int(cfg["lora_alpha"]), "n": len(seeds), "seeds": seeds,
            "weights": [m["weight"] for m in rep["members"]], "svd_rank": rep.get("svd_rank"),
            "worst_rel_fro": chk["worst_rel_fro"], "energy": (rep.get("energy_kept") or {}).get("min")}


F = soup_facts()
SEEDS_TXT = "·".join(str(s) for s in F["seeds"])
OTHERS_TXT = "·".join(str(s) for s in F["seeds"] if s != 42)
SVD_TXT = (f", 이어 붙인 r={16 * F['n']}을 모듈마다 최적 rank-{F['r']} 근사(SVD)로 줄임" if F["svd_rank"] else "")
_orig_readme = B.build_readme
_orig_assets = B.build_assets


def readme_m2(old, m1_bytes, m2_bytes):
    t = _orig_readme(old, m1_bytes, m2_bytes)
    t = B.once(
        t,
        "`members/m2/` 자리에는 12/09 B200 학습의 `hlr2e4_all` 4에폭(r=16, lr=2e-4, 외부 사진 없음)을 넣었습니다.",
        f"`members/m2/` 자리에는 `hlr2e4_all` 4에폭(lr=2e-4, 외부 사진 없음)을 시드 {SEEDS_TXT}로 학습한 어댑터 {F['n']}개를 "
        f"같은 무게로 rank 이어 붙여 결합한 LoRA soup `{TAG}`(r={F['r']}, alpha={F['alpha']}{SVD_TXT})를 넣었습니다"
        f"(시드 42는 12/09 B200 학습본으로 앞 판의 2차 멤버와 같은 어댑터, 시드 {OTHERS_TXT}는 2026-12-13 같은 레시피로 학습). "
        "결합 임계값·캐스케이드 비율·시간 계획은 앞 판(시드 42 단일 어댑터로 정한 값)을 그대로 씁니다.",
        "m2_banner",
    )
    t = B.once(t, "2차 머리줄 멤버 m2(`hlr2e4_all` e4, r=16)",
               f"2차 머리줄 멤버 m2(`hlr2e4_all` e4 {F['n']}-시드 soup `{TAG}`, r={F['r']})", "m2_overview")
    t = B.once(
        t,
        f"| `members/m2/` | 2차 머리줄 멤버 `hlr2e4_all` epoch-4(LoRA r=16, alpha=32, lr=2e-4, bf16 {m2_bytes:,}바이트, 외부 사진 없음) |",
        f"| `members/m2/` | 2차 머리줄 멤버 `{TAG}`(`hlr2e4_all` epoch-4 시드 {SEEDS_TXT} 결합 LoRA soup r={F['r']}, alpha={F['alpha']}, "
        f"bf16 {m2_bytes:,}바이트, 외부 사진 없음) |",
        "m2_table",
    )
    t = B.once(t, "(`members/m2`: `hlr2e4_all` e4 r=16)", f"(`members/m2`: `{TAG}` r={F['r']})", "m2_flow")
    t = B.once(t, "m2(`hlr2e4_e4`, 무게 1.0, 1,048,576픽셀)", f"m2(`{TAG}`, 무게 1.0, 1,048,576픽셀)", "m2_knobs")
    losses = ", ".join(f"시드 {s} {LOSS[s]:.4f}" for s in F["seeds"] if s != 42 and s in LOSS)
    check_txt = (f"Frobenius 상대 오차 최대 {F['worst_rel_fro']:.2g} 검증" if not F["svd_rank"]
                 else f"rank-{F['r']} 근사, 결합 업데이트 대비 Frobenius 상대 오차 최대 {F['worst_rel_fro']:.3g}")
    t = B.once(
        t,
        "는 4에폭 학습 손실 0.2136입니다.",
        "는 4에폭 학습 손실 0.2136입니다. "
        f"같은 레시피의 시드 {OTHERS_TXT}는 2026-12-13 Hugging Face 임시 샌드박스(NVIDIA H200 1장, PyTorch 2.11.0+cu128, "
        "transformers 5.2.0, peft 0.19.1)에서 학습했습니다: 학습 저장소의 big/sandbox_hlrseed.sh가 같은 인자 배열을 시드 42로 "
        "돌리면 원 어댑터의 설정 해시(be9a1b16…)와 행 해시(cd64ab07…)가 그대로 나오는지 학습 전에 확인했고, "
        f"5에폭 코사인 스케줄의 4에폭 264스텝에서 저장했습니다(4에폭 학습 손실 {losses}). "
        f"어댑터 {F['n']}개는 학습 저장소의 tools/lora_soup.py로 1/{F['n']}씩 결합했습니다({check_txt}).",
        "m2_train",
    )
    return t


def assets_m2(old_text, m1_sha, m1_bytes, m2_sha, m2_bytes, cl_sha, n_cases, n_arts):
    txt = _orig_assets(old_text, m1_sha, m1_bytes, m2_sha, m2_bytes, cl_sha, n_cases, n_arts)
    txt = B.once(txt, "hlr2e4_e4 r=16, 경계 65% 캐스케이드", f"{TAG} r={F['r']}, 경계 65% 캐스케이드", "a_use_r")
    data = json.loads(txt)
    a = data["assets"]
    i = next(k for k, x in enumerate(a) if x["name"].startswith("직접 학습한 LoRA 어댑터 hlr2e4 epoch-4"))
    m = a[i]
    m["name"] = (f"직접 학습한 LoRA 어댑터 hlr2e4 epoch-4 시드 {SEEDS_TXT}의 LoRA soup {TAG} "
                 "(2차 머리줄 멤버, members/m2 자리, 외부 데이터 없음, Qwen3.8-27B)")
    m["source"] = (m["source"] + f". 시드 {OTHERS_TXT}: 같은 학습 코드와 인자로 Hugging Face 임시 샌드박스 NVIDIA H200 1장, "
                   "Python 3.12, PyTorch 2.11.0+cu128, transformers 5.2.0, peft 0.19.1, 2026-12-13 (학습 저장소 big/sandbox_hlrseed.sh)")
    m["revision"] = (
        f"{TAG}: hlr2e4_all epoch-4 시드 {SEEDS_TXT}(각 LoRA r=16, alpha=32, 학습률 2e-4, 5에폭 코사인 스케줄 중 4에폭 264스텝, "
        "학습 행 1,044개, 학습 형식 v1h_v1c, 외부 사진 없음, 2에폭부터 판정 손실 섞기 0.3, 위험없음 행 판정 손실 가중 2.0, "
        "프롬프트 system_prompt_v1c_h.txt; 시드만 다름, 행 해시 cd64ab07…, 시드 42의 설정 해시 be9a1b16…를 같은 인자로 재현 확인)를 "
        f"무게 1/{F['n']}씩 rank 이어 붙이기(A = vstack(A_i), B = hstack(w_i·s_i·B_i), s_i = 2)로 결합한 LoRA r={F['r']}, "
        f"lora_alpha={F['alpha']}, use_rslora 없음{SVD_TXT}(언어 모델 496모듈). 4에폭 학습 손실: 시드 42 0.2136"
        + "".join(f", 시드 {s} {LOSS[s]:.4f}" for s in F["seeds"] if s != 42 and s in LOSS)
        + f". 제출물 members/m2/adapter_model.safetensors sha256:{m2_sha} ({m2_bytes:,}바이트). 결합 임계값은 시드 42 단일 어댑터 기준 값"
    )
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


B.build_readme = readme_m2
B.build_assets = assets_m2


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("assemble", "pack"):
        raise SystemExit("usage: build_m2_soup1_hlrseeds_cl7.py assemble | pack OUT.zip")
    print("soup", json.dumps(F), "zip", B.ZIP_NAME, flush=True)
    if sys.argv[1] == "assemble":
        B.cmd_assemble()
        rep = json.loads(B.REPORT_PATH.read_text(encoding="utf-8"))
        rep["ticket"] = f"M2_soup1_{TAG}_cl7"
        rep["m2_soup"] = dict(F, dir=str(SOUP_DIR), tar=str(SOUP_TAR), check=str(SOUP_CHECK))
        rep["members"]["m2"]["r"] = F["r"]
        B.REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"M2SOUP_ASSEMBLE_OK zip={B.ZIP_NAME} bytes={rep['zip_bytes_projected']} pct={rep['zip_pct_of_20gb']}")
    else:
        B.cmd_pack(Path(sys.argv[2]))


if __name__ == "__main__":
    main()
