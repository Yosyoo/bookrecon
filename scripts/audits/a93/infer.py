"""Optional isolated MLX worker. Never executes generated SVG or model repo code."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

from bookrecon.harness.prompts import svg_candidate_prompt


def run(root, kind, weights, label, budget=2048, penalty=1.0):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image

    model, processor = load(str(weights), trust_remote_code=False)
    for scan in sorted(root.glob("*/scan.png")):
        dest = scan.parent / label
        if dest.exists():
            raise FileExistsError(dest)
        dest.mkdir()
        with Image.open(scan) as im:
            prompt = svg_candidate_prompt(kind, *im.size)
        msg = apply_chat_template(processor, model.config, prompt, num_images=1)
        start = time.monotonic()
        response = generate(
            model,
            processor,
            prompt=msg,
            image=str(scan),
            max_tokens=budget,
            temperature=0,
            verbose=False,
            repetition_penalty=penalty,
        )
        tokens = response.generation_tokens
        (dest / "raw.txt").write_text(response.text)
        (dest / "info.json").write_text(
            json.dumps(
                {
                    "model": kind,
                    "path": str(weights),
                    "prompt": msg,
                    "version": version("mlx-vlm"),
                    "penalty": penalty,
                    "tokens": tokens,
                    "budget": budget,
                    "seconds": time.monotonic() - start,
                    "complete": tokens < budget,
                }
            )
        )
        print(dest, tokens, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        sys.argv[2],
        Path(sys.argv[3]),
        sys.argv[4],
        penalty=float(sys.argv[5]) if len(sys.argv) > 5 else 1.0,
    )
