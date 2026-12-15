"""How the training photos spread over visual-token grids, and what padding-free batching buys.

    .venv/bin/python -m kw.gridstats            # prints the report and writes docs/격자분포.md
    .venv/bin/python -m kw.gridstats --no-write

Only the image headers are read (pixel size); no pixel is decoded. The grid of a photo is computed
with the image processor's own resize rule through kw.rt.vlm.grid_for_size, and batches are planned
with kw.rt.vlm.plan_grid_batches, the function the runner uses. Two pixel caps are compared:
384*32*32 (baseline) and 1024*32*32 (the first resolution variant).

The report answers: how many distinct grids there are, how many photos the five most common grids
cover, and how many batches of 16 come out padding-free, for all 1,045 photos and for random
200-photo sets (the size of the Public evaluation). When data/train_fmt/v1/train.jsonl is there, the
answer lengths of the labels give the decode steps of each batching plan (a batch decodes until its
longest answer ends). Re-running writes a byte-identical file. Dev-only (not shipped).
"""

import argparse
import json
import random
import statistics
import sys
from collections import Counter

from kw import paths
from kw.rt import vlm

DOC = paths.REPO / "docs" / "격자분포.md"
PREPROCESSOR = paths.BASELINE_DIR / "base_model" / "preprocessor_config.json"
TOKENIZER_DIR = paths.BASELINE_DIR / "base_model"            # tokenizer files only; weights are never read
TARGETS = paths.DATA / "train_fmt" / "v1" / "train.jsonl"
CAPS = (384, 1024)                                           # visual tokens; pixels = cap * 32 * 32
MIN_TOKENS = 128
BATCH = 16
EVAL_SIZE = 200
DRAWS = 300
SEED = 0
POOL_OPTIONS = (0, 2, 3, 4, 8)

# Rough per-step decode cost on the L4 (research 11, corrected figures at batch 16: about 77 ms without
# padding and 194 ms with padding, of which about 33 ms is reading the weights once). An estimate
# only; it is here to rank the plans, not to predict minutes.
WEIGHTS_MS = 33.0
PER_SEQ_PURE_MS = (77.0 - WEIGHTS_MS) / 16
PER_SEQ_PADDED_MS = (194.0 - WEIGHTS_MS) / 16


def load_sizes():
    """[(sample_id, height, width)] for every training photo, in train.jsonl order."""
    rows = [json.loads(line) for line in paths.TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(row["sample_id"], *vlm.image_size(paths.TRAIN_DIR / row["image"])) for row in rows]


def processor_geometry():
    cfg = json.loads(PREPROCESSOR.read_text(encoding="utf-8"))
    return int(cfg["patch_size"]), int(cfg["merge_size"])


def grids_for(sizes, cap):
    patch, merge = processor_geometry()
    unit = (patch * merge) ** 2
    return [vlm.grid_for_size(h, w, patch, merge, MIN_TOKENS * unit, cap * unit) for _sid, h, w in sizes]


def target_tokens():
    """{sample_id: answer tokens + end-of-turn} from the converted labels, or {} when unavailable."""
    if not TARGETS.is_file():
        return {}
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    out = {}
    for line in TARGETS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["sample_id"]] = len(tokenizer.encode(row["target"], add_special_tokens=False).ids) + 1
    return out


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def distribution(grids):
    counts = Counter(grids)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    tokens = [r * c for r, c in grids]
    sizes = list(counts.values())
    return {
        "n": len(grids),
        "distinct": len(counts),
        "top": ranked[:5],
        "top5_share": sum(n for _g, n in ranked[:5]) / len(grids),
        "tokens_mean": statistics.fmean(tokens),
        "tokens_median": statistics.median(tokens),
        "tokens_p90": percentile(tokens, 0.9),
        "tokens_max": max(tokens),
        "groups_ge16": (sum(1 for n in sizes if n >= 16), sum(n for n in sizes if n >= 16)),
        "groups_8_15": (sum(1 for n in sizes if 8 <= n < 16), sum(n for n in sizes if 8 <= n < 16)),
        "groups_2_7": (sum(1 for n in sizes if 2 <= n < 8), sum(n for n in sizes if 2 <= n < 8)),
        "groups_1": sum(1 for n in sizes if n == 1),
    }


def plan_summary(indices, grids, lengths, batch, pool_below, plain=False):
    """Counts for one batching plan over the photos `indices` (positions into grids)."""
    if plain:
        batches = [indices[s:s + batch] for s in range(0, len(indices), batch)]
    else:
        batches = vlm.plan_grid_batches(indices, [grids[i] for i in indices], batch, pool_below)
    out = Counter()
    for members in batches:
        pure = len({grids[i] for i in members}) == 1
        out["batches"] += 1
        out["pure_batches" if pure else "padded_batches"] += 1
        out["full_pure_batches"] += pure and len(members) == batch
        out["photos_in_full_pure"] += len(members) if pure and len(members) == batch else 0
        out["photos_pure"] += len(members) if pure else 0
        out["single_batches"] += len(members) == 1
        if lengths:
            steps = max(lengths[i] for i in members)
            per_seq = PER_SEQ_PURE_MS if pure else PER_SEQ_PADDED_MS
            out["steps"] += steps
            out["steps_pure" if pure else "steps_padded"] += steps
            out["model_ms"] += steps * (WEIGHTS_MS + per_seq * len(members))
    return out


def simulate(grids, lengths, batch, pool_below, plain=False, n=EVAL_SIZE, draws=DRAWS, seed=SEED):
    """Mean counts over random n-photo sets (seeded), for one plan."""
    population = [i for i in range(len(grids)) if not lengths or i in lengths]
    rng = random.Random(seed)
    total = Counter()
    for _ in range(draws):
        total.update(plan_summary(sorted(rng.sample(population, n)), grids, lengths, batch, pool_below, plain))
    return {key: value / draws for key, value in total.items()}


def build_report():
    sizes = load_sizes()
    by_id = target_tokens()
    lengths = {i: by_id[sid] for i, (sid, _h, _w) in enumerate(sizes) if sid in by_id}
    report = {"n_photos": len(sizes), "n_with_target": len(lengths), "caps": {}}
    for cap in CAPS:
        grids = grids_for(sizes, cap)
        entry = {"distribution": distribution(grids),
                 "all": plan_summary(list(range(len(grids))), grids, None, BATCH, 0),
                 "plans": {}}
        entry["plans"]["plain"] = simulate(grids, lengths, BATCH, 0, plain=True)
        for pool in POOL_OPTIONS:
            entry["plans"][f"pool{pool}"] = simulate(grids, lengths, BATCH, pool)
        report["caps"][cap] = entry
    return report


def _grid_text(grid):
    return f"{grid[0]}x{grid[1]} ({grid[0] * grid[1]}토큰)"


def render(report):
    has_steps = report["n_with_target"] > 0
    lines = [
        "# 사진별 시각 토큰 격자 분포",
        "",
        "같은 격자 크기의 사진끼리 묶으면 배치에 패딩이 없어집니다. 이 문서는 그 묶음이 실제로 얼마나 만들어지는지를 학습 사진으로 센 결과입니다.",
        "",
        "- 만드는 명령: `.venv/bin/python -m kw.gridstats` (다시 돌리면 같은 파일이 나옵니다)",
        f"- 대상: 학습 사진 {report['n_photos']:,}장. 파일 헤더의 가로·세로만 읽었고 화소는 열지 않았습니다.",
        "- 격자 계산: 프로세서의 크기 조정 규칙(`smart_resize`, 32픽셀 단위)을 그대로 썼습니다. 최소 128토큰, 최대는 아래 두 가지입니다.",
        f"- 배치 크기 {BATCH}, 묶는 방법은 실행 코드와 같은 함수(`kw.rt.vlm.plan_grid_batches`)입니다.",
        "- 평가셋의 크기 분포는 모릅니다. 아래 200장 표는 학습 사진에서 무작위로 200장을 뽑은 모의 결과이고, 평가셋이 학습셋과 비슷하다는 가정에 기대고 있습니다.",
        "",
        "## 1. 격자 분포",
        "",
        "| 항목 | 최대 384토큰 (베이스라인) | 최대 1,024토큰 |",
        "|---|---|---|",
    ]
    d = {cap: report["caps"][cap]["distribution"] for cap in CAPS}

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(d[cap]) for cap in CAPS) + " |")

    row("서로 다른 격자 수", lambda x: f"{x['distinct']}종")
    row("가장 흔한 5종에 속한 사진", lambda x: f"{x['top5_share'] * 100:.1f}%")
    row("가장 흔한 5종", lambda x: "<br>".join(f"{_grid_text(g)} {n}장" for g, n in x["top"]))
    row("16장 이상 모이는 격자", lambda x: f"{x['groups_ge16'][0]}종, {x['groups_ge16'][1]}장")
    row("8~15장 모이는 격자", lambda x: f"{x['groups_8_15'][0]}종, {x['groups_8_15'][1]}장")
    row("2~7장 모이는 격자", lambda x: f"{x['groups_2_7'][0]}종, {x['groups_2_7'][1]}장")
    row("한 장뿐인 격자", lambda x: f"{x['groups_1']}종")
    row("사진당 이미지 토큰 (평균 / 중앙값 / 90% / 최대)",
        lambda x: f"{x['tokens_mean']:.0f} / {x['tokens_median']:.0f} / {x['tokens_p90']} / {x['tokens_max']}")
    lines += [
        "",
        f"## 2. 전체 {report['n_photos']:,}장을 16장씩 묶으면",
        "",
        "| 항목 | 최대 384토큰 | 최대 1,024토큰 |",
        "|---|---|---|",
    ]
    a = {cap: report["caps"][cap]["all"] for cap in CAPS}
    n = report["n_photos"]
    lines.append("| 배치 수 (모두 패딩 없음) | " + " | ".join(f"{a[cap]['batches']}개" for cap in CAPS) + " |")
    lines.append("| 그중 16장을 꽉 채운 배치 | " + " | ".join(
        f"{a[cap]['full_pure_batches']}개 ({a[cap]['photos_in_full_pure']}장, {a[cap]['photos_in_full_pure'] / n * 100:.0f}%)"
        for cap in CAPS) + " |")
    lines.append("| 한 장짜리 배치 | " + " | ".join(f"{a[cap]['single_batches']}개" for cap in CAPS) + " |")
    lines.append("| 참고: 순서대로 16장씩 자르면 | " + " | ".join(f"{-(-n // BATCH)}개 (거의 모두 패딩 있음)" for _cap in CAPS) + " |")
    lines += [
        "",
        f"## 3. {EVAL_SIZE}장 평가를 모의하면 (무작위 {DRAWS}회 평균, 시드 {SEED})",
        "",
        "묶는 방법은 세 가지를 견줍니다.",
        "",
        "- 순서대로: 베이스라인처럼 manifest 순서로 16장씩 자릅니다.",
        "- 같은 격자만: 격자가 같은 사진만 한 배치에 넣습니다. 남는 사진은 작은 배치나 한 장짜리 배치가 됩니다.",
        "- 같은 격자 + 자투리 모음 k: 같은 격자로 묶되, k장 미만으로 남은 자투리는 한데 모아 16장씩 돌립니다(이 배치들은 패딩이 생깁니다). 실행 코드에서는 `pool_below` 값입니다.",
        "",
    ]
    names = [("plain", "순서대로")] + [(f"pool{p}", "같은 격자만" if p == 0 else f"같은 격자 + 자투리 모음 {p}") for p in POOL_OPTIONS]
    for cap in CAPS:
        plans = report["caps"][cap]["plans"]
        lines += [f"### 최대 {cap:,}토큰", ""]
        head = "| 묶는 방법 | 배치 수 | 패딩 없는 배치 | 패딩 없는 배치에 든 사진 | 16장 꽉 찬 패딩 없는 배치 | 한 장짜리 배치 |"
        rule = "|---|---|---|---|---|---|"
        if has_steps:
            head += " 디코드 스텝 (패딩 없음 + 있음) | 모형 시간 |"
            rule += "---|---|"
        lines += [head, rule]
        for key, label in names:
            p = Counter(plans[key])
            text = (f"| {label} | {p['batches']:.1f} | {p['pure_batches']:.1f} | {p['photos_pure']:.0f}장 | "
                    f"{p['full_pure_batches']:.1f} | {p['single_batches']:.1f} |")
            if has_steps:
                text += f" {p['steps']:,.0f} ({p['steps_pure']:,.0f} + {p['steps_padded']:,.0f}) | {p['model_ms'] / 1000:.0f}초 |"
            lines.append(text)
        lines.append("")
    if has_steps:
        lines += [
            f"디코드 스텝은 변환된 정답(`data/train_fmt/v1/train.jsonl`, {report['n_with_target']:,}장)의 토큰 수로 계산했습니다. 배치는 그 안에서 가장 긴 답이 끝날 때까지 돌기 때문에, 배치마다 가장 긴 답의 길이를 더한 값입니다. 모델이 정답과 같은 길이로 답한다고 가정했고, Y/N 줄(v1h)은 넣지 않았습니다.",
            "",
            f"모형 시간은 추정입니다. 리서치 11의 L4 보정값(16장 배치 한 스텝이 패딩 없이 약 77ms, 패딩이 있으면 약 194ms)에서 한 스텝 = {WEIGHTS_MS:.0f}ms + 사진당 {PER_SEQ_PURE_MS:.2f}ms(패딩 없음) 또는 {PER_SEQ_PADDED_MS:.2f}ms(패딩 있음)로 풀어 쓴 값이고, 실측이 아닙니다. 프롬프트 처리(prefill)와 모델 로드는 빠져 있고, 이미지 토큰 수에 따른 차이도 넣지 않았습니다(그래서 순서대로 묶는 줄은 두 상한에서 같은 값입니다). 방법끼리의 순서를 보는 용도로만 씁니다.",
            "",
        ]
    lines += ["## 4. 읽는 법", ""]
    p384 = {key: Counter(value) for key, value in report["caps"][384]["plans"].items()}
    d384 = d[384]
    lines += [
        f"- 격자는 몇 종에 몰려 있지만 꼬리가 깁니다. 384토큰 상한에서 격자는 {d384['distinct']}종이고 상위 5종에 사진의 {d384['top5_share'] * 100:.0f}%가 들어갑니다. 큰 사진은 상한에 맞춰 줄어들면서 가로세로 비율만 남기 때문에 4:3 사진이 한 격자(16x22)로 모입니다. 작은 사진은 원래 크기대로 들어가서 격자가 제각각입니다.",
        f"- 200장을 같은 격자로만 묶으면 배치가 약 {p384['pool0']['batches']:.0f}개로 늘어납니다(순서대로 자르면 {p384['plain']['batches']:.0f}개). 16장을 꽉 채우는 배치는 약 {p384['pool0']['full_pure_batches']:.0f}개뿐이고 한 장짜리가 약 {p384['pool0']['single_batches']:.0f}개 생깁니다.",
    ]
    if has_steps:
        best = min((key for key in p384), key=lambda key: p384[key]["model_ms"])
        label = dict(names)[best]
        lines += [
            f"- 모형 시간이 가장 짧은 방법은 `{label}`입니다({p384[best]['model_ms'] / 1000:.0f}초). 순서대로는 {p384['plain']['model_ms'] / 1000:.0f}초, 같은 격자만은 {p384['pool0']['model_ms'] / 1000:.0f}초입니다. 자투리 모음 2~4 사이는 차이가 작습니다. 이 차이는 모형의 가정(패딩 유무에 따른 스텝 시간)에서 나오므로, 어느 쪽을 쓸지는 L4에서 bench200으로 재서 정해야 합니다.",
            "- 같은 격자만 묶으면 디코드 스텝 합계는 오히려 늘어납니다(작은 배치마다 가장 긴 답까지 돌기 때문). 그래도 모형 시간이 줄어드는 것은 패딩 없는 스텝이 훨씬 싸다는 가정 때문입니다. 이 가정이 L4에서 틀리면 순서가 뒤집힙니다.",
        ]
    lines += [
        "- 판단: 패딩 없는 배치는 쓸 만합니다. 다만 \"같은 격자만\"을 고집하면 한두 장짜리 배치가 많아집니다. 실행 코드의 기본값은 계약대로 같은 격자만 묶는 것이고(`pool_below` 0), 자투리를 모을지는 값 하나로 바꿀 수 있게 해 두었습니다. L4에서 잴 세 가지는 순서대로, 같은 격자만, 자투리 모음(2~4)입니다.",
        "- 상한을 1,024토큰으로 올리면 격자가 더 흩어져 패딩 없는 큰 배치가 줄어듭니다. 해상도를 올릴 때는 이 표의 오른쪽 열을 같이 봐야 합니다.",
        "",
        "## 5. 한계",
        "",
        "- 평가 사진의 크기 분포를 모릅니다. 키트 예시 10장은 학습 사진과 화소 크기가 같았지만 10장뿐입니다.",
        "- 스텝당 시간은 실측이 아닙니다. L4에서 `python -m kw.infer_val --plan chunk|grid --pool-below N`으로 같은 사진을 돌려 배치별 초를 비교하면 됩니다(`docs/실험B_실행.md`).",
        "- 학습 사진 PNG에는 EXIF 방향 정보가 없었습니다. 평가 JPEG에 방향 정보가 있으면 실행 코드는 회전한 뒤의 크기로 격자를 계산합니다.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="학습 사진의 시각 토큰 격자 분포를 센다")
    parser.add_argument("--no-write", action="store_true", help="docs/격자분포.md 를 쓰지 않고 출력만 한다")
    args = parser.parse_args(argv)
    text = render(build_report())
    print(text)
    if not args.no_write:
        DOC.write_text(text, encoding="utf-8")
        print(f"저장: {DOC.relative_to(paths.REPO)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
