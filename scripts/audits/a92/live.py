import json
import sys
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import ocr_thread_prompt, thread_review_prompt
from bookrecon.ir.ocr_flow import validate
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from .scan import read, write


def live(d, ns, name):
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    folders = [d / str(n) for n in ns]
    pages = [[[i, *r[:5]] for i, r in enumerate(read(p / "ocr.json")["rows"], 1)] for p in folders]
    images = [p / "scan.png" for p in folders]
    prompt = ocr_thread_prompt
    if name == "review":
        prompt = thread_review_prompt
        folder = d / (f"flow-{read(d / 'plan.json')['choice']}")
        images.extend(sorted(folder.glob("trial-*.png")))
        if len(images) == len(ns):
            raise ValueError("Missing trial")
    error = ""
    for attempt in range(3):
        dest = d / f"{name}-indexed-{attempt}"
        dest.mkdir(mode=0o700)
        with record_model_calls(dest) as calls:
            raw = call_mllm_vision(
                prompt(pages, error), images, cfg, lossless=True, max_tokens=4000
            )
        write(dest / "ledger.json", calls)
        if not raw:
            raise RuntimeError("Vision unavailable")
        try:
            ans = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
            if isinstance(ans, dict):
                ans = ans.get("pages", [ans])
            validate(ans, pages)
        except (ValueError, KeyError, TypeError) as exc:
            error = f"Previous validation failed: {exc}. Regenerate all pages.\n"
            continue
        write(d / f"{name}.json", ans)
        return
    raise RuntimeError("Invalid visual grouping")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for key, m in read(root / "split.json").items():
        name = sys.argv[2]
        d = root / key
        if name == "pool":
            first = read(d / "plan.json")["choice"]
            for n in sorted(m["pool"][1:], key=lambda n: n != first):
                if not (d / f"probe{n}.json").exists():
                    live(d, [n], f"probe{n}")
                    print(key, n, flush=True)
            continue
        if not (d / f"{name}.json").exists():
            ns = {
                "review": m["target"],
                "seed": m["pool"][:1],
                "target": m["target"],
            }[name]
            live(d, ns, name)
            print(key, name, flush=True)
