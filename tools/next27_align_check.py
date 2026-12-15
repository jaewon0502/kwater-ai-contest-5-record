"""Check, before any GPU minute, that every training row's header Y/N tokens sit where --decision-mix /
--log-decision-loss expect them, with the real processor files of the base model (no weights, no photos).

    PYTHONPATH=<transformers 5.2 site> .venv/bin/python tools/next27_align_check.py --model <Qwen3.8-27B meta folder> \
        --train-file data/train_fmt/v1h_v1c/train.jsonl [--prompt-file prompts/system_prompt_v1c_h.txt] [--json out.json]

Runs kw.train_lora.check_decision_alignment (the check kw.train_lora itself runs before loading the model) and prints
the decision steps, the Y/N ids and the number of rows checked. Exit 1 at the first row that does not line up.
Dev-only (not shipped).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kw import train_lora  # noqa: E402
from kw.rt import header, vlm  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, default=REPO / "prompts" / "system_prompt_v1c_h.txt")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    rows = train_lora.load_rows(args.train_file)
    answers = train_lora.decision_answers(rows)
    processor = vlm.load_processor(args.model, vlm.MIN_PIXELS, vlm.MAX_PIXELS)
    model_type = json.loads((args.model / "config.json").read_text(encoding="utf-8")).get("model_type")
    steps, yn = header.decision_steps(processor.tokenizer), header.yn_token_ids(processor.tokenizer)
    prompt = args.prompt_file.read_text(encoding="utf-8")
    try:
        n = train_lora.check_decision_alignment(processor, prompt, rows, answers, steps, yn, model_type)
    except RuntimeError as exc:
        print(f"맞지 않음: {exc}")
        return 1
    report = {"model_type": model_type, "chat_template_kwargs": vlm.chat_template_kwargs(model_type),
              "decision_steps": steps, "header_tokens": header.header_token_count(processor.tokenizer),
              "yn_ids": list(yn), "rows_checked": n, "rows_with_hazard": sum(any(a) for a in answers),
              "prompt_file": args.prompt_file.name}
    text = json.dumps(report, ensure_ascii=False)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print("ALIGN_OK " + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
