"""Build & verify the 12/13 3rd-slot J_bon ticket (only if the J_bon fold-0 gate is GO and J_bon_all was trained):
the 12/12 ticket-2 submission (soup1 r=96 + hlr2e4_e4, c=0.65, thr x0.95, caselib v2.4.2) with the generation adapter J
replaced by J_bon_all (exact shipped J recipe; Best-of-N retargeted evidence/prevention/scene texts).

Runs the ticket-2 builder (read-only import of tickets_1212/build_m2_soup1_hlre4_t95_cl7.py) with a new OUT_ROOT and
ZIP name; adapter/ is swapped before the builder's audits; README.md and assets.json J entries are rewritten from the
pulled J_bon files (training summary, selection summary). Every final ZIP still passes assemble27.check_shipped_hashes
and pack_zip.check_zip.

Usage:
  06_코드/.venv/bin/python -I -B build_m2_soup1_hlre4_jbon_cl7.py assemble
  06_코드/.venv/bin/python -I -B build_m2_soup1_hlre4_jbon_cl7.py pack /Users/jaewon/kw_work_1209/tickets_1213/kwater_27b_M2_soup1_hlre4_c65_t95_cl7_jbon.zip
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True

T2 = Path("/Users/jaewon/kw_work_1209/tickets_1212/build_m2_soup1_hlre4_t95_cl7.py")
JB = Path(os.environ.get("KW_JBON_OUT", "/Users/jaewon/kw_work_1209/jbon_1212/out"))     # env only for the dry run
J_TAR = JB / "adapters/jbon_all_e3_bf16.tar"
J_DIR = Path(os.environ.get("KW_JBON_UNPACK", "/Users/jaewon/kw_work_1209/jbon_1212/jbon_all_unpacked"))
TRAIN_SUMMARY = JB / "training_summary_jbon_all.json"
SEL_SUMMARY = JB / "sel/train_jbon_all_summary.json"
OLD_J_SHA = "042275570dc16264ba0368e9c89ca545b4469b62d21d3c2702f19037b7492a73"
J_FILES = ("adapter_config.json", "adapter_model.safetensors", "kw_train_meta.json")
JUDGES = {
    "B": ("turboderp/gemma-4-31b-it-exl3", "a36a2d67f0ecfca70d4330cbc59338c85284ca44", "google/gemma-4-31B-it", "6bpw",
          "Apache-2.0 (https://ai.google.dev/gemma/docs/gemma_4_license)"),
    "A": ("turboderp/Qwen3.5-122B-A10B-exl3", "ddf8e2df4835f2718645ed8cd218a748a984379a", "Qwen/Qwen3.5-122B-A10B", "5bpw",
          "Apache-2.0"),
    "C": ("turboderp/HyperCLOVAX-SEED-Think-32B-exl3", "1edddd3151760537496bf3b309bc443acabeb6ee",
          "naver-hyperclovax/HyperCLOVAX-SEED-Think-32B", "6bpw", "HyperCLOVA X SEED 모델 라이선스(hyperclovax-seed)"),
}

spec = importlib.util.spec_from_file_location("t2build", T2)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
B.OUT_ROOT = Path(os.environ.get("KW_JBON_TICKET_ROOT", "/Users/jaewon/kw_work_1209/tickets_1213/M2_soup1_hlre4_jbon_cl7"))
B.WORK = B.OUT_ROOT / "submission"
B.REPORT_PATH = B.OUT_ROOT / "audit_report.json"
B.ZIP_NAME = "kwater_27b_M2_soup1_hlre4_c65_t95_cl7_jbon.zip"
TICKET = "M2_soup1_hlre4_jbon_cl7"
STATE = {}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def jbon_facts() -> dict:
    ts = json.loads(TRAIN_SUMMARY.read_text(encoding="utf-8"))
    ss = json.loads(SEL_SUMMARY.read_text(encoding="utf-8"))
    hist = sorted(ts["history"], key=lambda h: h["epoch"])
    bk = ss["by_kind"]
    return {
        "steps": int(ts["optimizer_steps"]), "seconds": float(ts["training_seconds"]),
        "loss": float(hist[-1]["train_loss"]), "rows_hash": ts["rows_hash"], "config_hash": ts["config_hash"],
        "n_rows": int(ts["n_rows"]), "trainable": int(ts["trainable_parameters"]),
        "haz_rep": int(bk["hazard"]["replaced"]), "haz_items": int(bk["hazard"]["items"]),
        "scn_rep": int(bk.get("scene", {}).get("replaced", 0)), "scn_items": int(bk.get("scene", {}).get("items", 0)),
        "gain": ss["mean_gain_replaced"], "by_pass": ss["replaced_by_pass"], "rows_sha": ss.get("rows_sha256"),
    }


def unpack_j() -> Path:
    src = J_DIR / "epoch-3-bf16"
    if not (src / "adapter_model.safetensors").is_file():
        src.mkdir(parents=True, exist_ok=True)
        with tarfile.open(J_TAR, "r") as tf:
            for fn in J_FILES:                       # extract only the three adapter files, by exact name
                m = tf.getmember(f"epoch-3-bf16/{fn}")
                assert m.isfile(), m.name
                with tf.extractfile(m) as fh, open(src / fn, "wb") as out:
                    for blk in iter(lambda: fh.read(1 << 24), b""):
                        out.write(blk)
    for fn in J_FILES:
        assert (src / fn).is_file(), f"missing {src / fn}"
    return src


def swap_adapter():
    src = unpack_j()
    dst = B.WORK / "adapter"
    old_cfg = json.loads((dst / "adapter_config.json").read_text(encoding="utf-8"))
    new_cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "use_rslora", "bias"):
        assert old_cfg.get(k) == new_cfg.get(k), f"adapter_config {k}: {old_cfg.get(k)} != {new_cfg.get(k)}"
    with tarfile.open(J_TAR, "r") as tf:
        h = hashlib.sha256()
        with tf.extractfile("epoch-3-bf16/adapter_model.safetensors") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        tar_sha = h.hexdigest()
    for fn in J_FILES:
        dp = dst / fn
        if dp.exists():
            dp.unlink()
        if fn == "adapter_model.safetensors":
            subprocess.run(["cp", "-c", str(src / fn), str(dp)], check=True)
        else:
            dp.write_bytes((src / fn).read_bytes())
        os.chmod(dp, 0o644)
    j_sha = sha256_file(dst / "adapter_model.safetensors")
    assert j_sha == tar_sha, f"J sha mismatch {j_sha} vs tar {tar_sha}"
    assert j_sha != OLD_J_SHA, "J_bon adapter equals the old J"
    STATE.update(j_sha=j_sha, j_bytes=(dst / "adapter_model.safetensors").stat().st_size, j_tar_sha=sha256_file(J_TAR))


_orig_caselib = B.build_caselib


def caselib_after_swap(base_cl):          # step 4 of the ticket-2 assemble: members are in place, audits not yet run
    swap_adapter()
    return _orig_caselib(base_cl)


B.build_caselib = caselib_after_swap
_orig_readme = B.build_readme
_orig_assets = B.build_assets


def readme_jbon(old, m1_bytes, m2_bytes):
    f = jbon_facts()
    t = _orig_readme(old, m1_bytes, m2_bytes)
    t = B.once(
        t,
        "생성 어댑터 J, kNN, 실행 코드(`main.py`, `big/`, `kw/`), 모델 본체는 앞 판과 바이트까지 같습니다.",
        f"kNN, 실행 코드(`main.py`, `big/`, `kw/`), 모델 본체, 머리줄 멤버·캐스케이드·임계값·사례집은 2회차 판"
        f"(`kwater_27b_M2_soup1_hlre4_c65_t95_cl7.zip`)과 바이트까지 같고, 생성 어댑터 J만 `J_bon_all`로 바꿨습니다: "
        f"J와 같은 레시피(r=16, alpha=32, 외부 사진 714장, 판정 손실 섞기 0.3·2에폭부터, 위험없음 가중 2.0, 3에폭)로 학습하되, "
        f"학습 문장 가운데 위험 항목 {f['haz_rep']}/{f['haz_items']}개와 장면 설명 {f['scn_rep']}/{f['scn_items']}개를 "
        f"J 자신이 학습 사진마다 세 번 샘플링해 쓴 후보 문장 중 두 오픈 VLM 채점기가 모두 기존 문장 이상, 평균은 더 높게 본 문장으로 바꿨습니다"
        f"(아래 「생성형 AI 사용」).",
        "jbon_banner",
    )
    t = B.once(
        t,
        "| `adapter/` | 생성 어댑터 J(LoRA r=16, alpha=32, 언어 모델 층 496개 모듈, bf16 233,607,464바이트) |",
        f"| `adapter/` | 생성 어댑터 `J_bon_all`(J와 같은 레시피, LoRA r=16, alpha=32, 언어 모델 층 496개 모듈, bf16 {STATE['j_bytes']:,}바이트) |",
        "jbon_table",
    )
    t = B.once(
        t,
        "- 실행 코드, 학습 코드, 학습과 실행에 같이 쓰는 시스템 프롬프트(`system_prompt.txt`)",
        "- J_bon 문장 재선별(2026-12-12~13): 학습 사진 1,045장마다 생성 어댑터 J(제출물과 같은 EXL3 엔진, 머리줄은 대회 라벨 코드로 고정)가 "
        "온도 0.45·0.65·0.80으로 세 번 쓴 후보 문장을, Hugging Face 임시 GPU 샌드박스에서 돌린 오픈 VLM 두 종"
        f"({JUDGES['B'][2]} {JUDGES['B'][3]} EXL3, {JUDGES['A'][2]} {JUDGES['A'][3]} EXL3)이 사진을 보고 "
        "판단 근거 40%·예방수칙 40%·출처 20%로 채점했고, 두 채점기 모두 기존 학습 문장보다 낮게 보지 않고 평균은 더 높게 본 후보만 "
        f"그 항목의 학습 목표로 바꿨습니다(위험 항목 {f['haz_rep']}개, 장면 설명 {f['scn_rep']}개, 평균 상승 {f['gain']:.2f}점/30). "
        "후보 길이는 기존 문장의 0.75~1.15배(장면 설명 0.60~1.40배), 한자·부정 표현이 든 후보는 뺐습니다. "
        f"선별에 쓰지 않은 세 번째 오픈 VLM({JUDGES['C'][2]} {JUDGES['C'][3]} EXL3)은 fold-0 검증 채점에만 썼습니다. "
        "머리줄, 위험 유형, 위험도 점수는 대회 라벨 그대로이고, 대회 사진은 상용 API에 보내지 않았으며 샌드박스는 결과를 받은 뒤 지웠습니다.\n"
        "- 실행 코드, 학습 코드, 학습과 실행에 같이 쓰는 시스템 프롬프트(`system_prompt.txt`)",
        "jbon_genai",
    )
    return t


def assets_jbon(old_text, m1_sha, m1_bytes, m2_sha, m2_bytes, cl_sha, n_cases, n_arts):
    f = jbon_facts()
    data = json.loads(_orig_assets(old_text, m1_sha, m1_bytes, m2_sha, m2_bytes, cl_sha, n_cases, n_arts))
    a = data["assets"]
    j = a[2]
    assert j["name"].startswith("직접 학습한 LoRA 어댑터 J (생성 어댑터"), j["name"]
    assert OLD_J_SHA in j["revision"], "old J sha not found in assets[2]"
    j["name"] = "직접 학습한 LoRA 어댑터 J_bon_all (생성 어댑터, J와 같은 레시피, Best-of-N 재선별 학습 문장, Qwen3.8-27B)"
    j["source"] = (
        "대회 제공 학습 데이터, 이 팀이 생성형 AI로 쓴 학습 문장('J 학습 문장' 항목)과 그 가운데 J 자신의 후보 문장으로 바꾼 항목"
        "(README.md 「생성형 AI 사용」의 J_bon), AI Hub 71407 외부 사진의 머리줄 라벨로 이 팀이 학습. 학습 저장소(06_코드 저장소)의 "
        "kw/train_lora.py(J와 같은 학습 코드). Hugging Face 임시 샌드박스 NVIDIA H200 1장, 2026-12-13, "
        f"학습 {f['seconds']:,.0f}초"
    )
    j["revision"] = (
        f"jbon_all epoch-3: Qwen3.8-27B(rev 37561816) 위 LoRA r=16, alpha=32, dropout 0.05, 언어 모델 층만(496모듈, 학습 파라미터 {f['trainable']:,}개), "
        f"학습률 1e-4, 기울기 누적 16, 3에폭 {f['steps']}스텝, 시드 42, 이미지 131,072~1,048,576픽셀, 학습 행 {f['n_rows']:,}개, "
        "2에폭부터 판정 손실 섞기 0.3, 위험없음 행의 판정 손실 가중 2.0, 외부 사진 714장 머리줄만 학습 등 J와 같은 레시피"
        f"(config_hash {f['config_hash'][:16]}…, 학습 행 rows_hash {f['rows_hash'][:16]}…). "
        f"J 학습 행에서 위험 항목 {f['haz_rep']}/{f['haz_items']}개의 판단 근거·예방수칙과 장면 설명 {f['scn_rep']}/{f['scn_items']}개를 "
        "J 자신의 후보 문장(3회 샘플링) 가운데 두 오픈 VLM 채점기가 모두 기존 이상, 평균은 더 높게 본 문장으로 바꿈; 머리줄·위험 유형·위험도 점수는 그대로. "
        f"마지막 에폭 학습 손실 {f['loss']:.4f}. 제출물 adapter/adapter_model.safetensors sha256:{STATE['j_sha']} ({STATE['j_bytes']:,}바이트). "
        "fold-0 검증용 J_bon_f0 어댑터는 제출물에 넣지 않음"
    )
    insert_at = max(i for i, x in enumerate(a) if x.get("kind") == "model") + 1
    for key, role in (("B", "J_bon 후보 문장 선별 채점기(사진을 보고 판단 근거·예방수칙·출처 채점)"),
                      ("A", "J_bon 후보 문장 선별 채점기(사진을 보고 판단 근거·예방수칙·출처 채점, B가 기존 이상으로 본 후보만)"),
                      ("C", "J_bon fold-0 독립 검증 채점기(선별에는 쓰지 않음)")):
        repo, rev, base, bpw, lic = JUDGES[key]
        a.insert(insert_at, {
            "kind": "model",
            "name": f"{base} (turboderp EXL3 {bpw} 양자화본, J_bon 채점기 {key}, 제출물에 넣지 않음)",
            "source": f"https://huggingface.co/{repo}",
            "revision": f"{rev} (가지 {bpw}). Hugging Face 임시 GPU 샌드박스(NVIDIA H200)에서 exllamav3로만 실행, 결과를 받은 뒤 샌드박스 삭제",
            "license": lic,
            "use": role,
        })
        insert_at += 1
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


B.build_readme = readme_jbon
B.build_assets = assets_jbon


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("assemble", "pack"):
        raise SystemExit("usage: build_m2_soup1_hlre4_jbon_cl7.py assemble | pack OUT.zip")
    if sys.argv[1] == "assemble":
        jbon_facts()                       # fail early if the pulled J_bon files are missing
        B.cmd_assemble()
        rep = json.loads(B.REPORT_PATH.read_text(encoding="utf-8"))
        rep["ticket"] = TICKET
        rep["generation_adapter"] = {"src_tar": str(J_TAR), "tar_sha256": STATE["j_tar_sha"], "sha256": STATE["j_sha"],
                                     "bytes": STATE["j_bytes"], "old_j_sha256": OLD_J_SHA}
        rep["jbon"] = jbon_facts()
        B.REPORT_PATH.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"JBON_ASSEMBLE_OK j_sha={STATE['j_sha']}")
    else:
        B.cmd_pack(Path(sys.argv[2]))


if __name__ == "__main__":
    main()
