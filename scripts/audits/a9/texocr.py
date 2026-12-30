"""Official TexOCR-RL inference recipe. Keep optional ML dependencies isolated."""

import json
import sys
import time
from pathlib import Path

from bookrecon.harness.prompts import texocr_page_prompt


def run(root, model_dir, processor_dir, device):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.float16 if device == "mps" else torch.float32,
        )
        .eval()
        .to(device)
    )
    for scan in sorted(root.glob("*/scan.png")):
        folder = scan.parent / "texocr"
        folder.mkdir()
        with Image.open(scan) as im:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im.convert("RGB")},
                        {"type": "text", "text": texocr_page_prompt()},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
        start = time.monotonic()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
        output = ids[0, inputs.input_ids.shape[-1] :].tolist()
        text = processor.batch_decode(
            [output], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        elapsed = time.monotonic() - start
        (folder / "raw.txt").write_text(text)
        (folder / "info.json").write_text(
            json.dumps(
                {
                    "model": model_dir.name,
                    "processor": (processor_dir / "revision.txt").read_text().strip(),
                    "device": device,
                    "dtype": str(model.dtype),
                    "tokens": len(output),
                    "seconds": elapsed,
                    "complete": output[-1] in model.generation_config.eos_token_id,
                }
            )
        )
        print(scan.parent.name, len(output), elapsed, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
