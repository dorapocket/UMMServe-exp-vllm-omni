# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
End-to-end offline inference for Show-o2-1.5B.

Supports three modalities: text2img, img2text, text2text.

Text-to-image:
    python end2end.py --prompt "A cute cat sitting on a windowsill"

Image understanding:
    python end2end.py --modality img2text \
        --prompt "Please describe this image in detail." --image photo.jpg

Text chat:
    python end2end.py --modality text2text \
        --prompt "What is the capital of France?"

See README.md for more examples.
"""

import argparse
import os

from PIL import Image

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

DEFAULT_MODEL = "/home/t-guoyuli/vllm-mot/baselines/models/Show-o2-1.5B"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Show-o2-1.5B text-to-image / understanding / chat via vLLM-Omni.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--modality",
        default="auto",
        choices=["auto", "text2img", "img2text", "text2text"],
        help="Task modality. 'auto' infers from --image (img2text if images, else text2img).",
    )
    parser.add_argument(
        "--prompt",
        default="A cute cat sitting on a windowsill, soft natural light",
        help="Text prompt for generation, question for understanding, or chat message.",
    )
    parser.add_argument(
        "--image",
        nargs="+",
        metavar="PATH",
        default=None,
        help="Input image path(s) for img2text (only the first is used).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=".",
        help="Output directory to save generated images.",
    )
    # Image dimensions (Show-o2 generates square images; 432 is the trained default)
    parser.add_argument("--height", type=int, default=432, help="Height of generated image.")
    parser.add_argument("--width", type=int, default=432, help="Width of generated image.")

    # Generation parameters
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic results.")
    parser.add_argument("--num-steps", type=int, default=50, help="Number of flow-matching time points (N-1 Euler steps).")
    parser.add_argument("--guidance-scale", type=float, default=5.0, help="Classifier-free guidance scale (0 disables CFG).")
    parser.add_argument(
        "--time-shifting-factor",
        type=float,
        default=3.0,
        help="Time shifting factor for the flow-matching schedule: t <- t / (t + s - s*t).",
    )

    # Text generation parameters (for text2text / img2text)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=300,
        help="Max new tokens for text generation (text2text / img2text).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for text generation (used when --top-k > 1).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="Top-k for text generation (1 = greedy, matching the reference).",
    )

    # Advanced
    parser.add_argument(
        "--cfg-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for CFG parallelism (cond/uncond branch split).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable torch.compile and force eager execution.",
    )

    return parser.parse_args()


def _resolve_modality(args):
    """Determine the effective modality from CLI args."""
    if args.modality != "auto":
        return args.modality
    return "img2text" if args.image is not None else "text2img"


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    modality = _resolve_modality(args)
    is_text_output = modality in ("text2text", "img2text")
    has_images = modality == "img2text"

    omni = Omni(
        model=args.model,
        enforce_eager=args.enforce_eager,
        cfg_parallel_size=args.cfg_parallel_size,
    )

    extra_args = {
        "guidance_scale": args.guidance_scale,
        "time_shifting_factor": args.time_shifting_factor,
    }
    if is_text_output:
        extra_args["max_new_tokens"] = args.max_tokens
        extra_args["temperature"] = args.temperature
        extra_args["top_k"] = args.top_k

    sampling_params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        seed=args.seed,
        num_inference_steps=args.num_steps,
        extra_args=extra_args,
    )

    print(f"\n{'=' * 60}")
    print(f"Show-o2 Configuration ({modality}):")
    print(f"  Model          : {args.model}")
    if not is_text_output:
        print(f"  Image size     : {args.width}x{args.height}")
        print(f"  Steps          : {args.num_steps}")
        print(f"  Guidance scale : {args.guidance_scale}")
        print(f"  Time shifting  : {args.time_shifting_factor}")
    if has_images:
        print(f"  Input images   : {args.image}")
    if is_text_output:
        print(f"  Max tokens     : {args.max_tokens}")
        print(f"  Temperature    : {args.temperature}")
        print(f"  Top-k          : {args.top_k}")
    print(f"  Seed           : {args.seed}")
    print(f"  CFG size       : {args.cfg_parallel_size}")
    print(f"{'=' * 60}\n")

    # Build prompt dict
    if has_images:
        if not args.image:
            raise ValueError(f"{modality} requires --image.")
        input_images = [Image.open(p).convert("RGB") for p in args.image]
        prompt_dict = {
            "prompt": args.prompt,
            "multi_modal_data": {"image": input_images},
            "modalities": ["text"],
        }
    elif is_text_output:
        prompt_dict = {"prompt": args.prompt, "modalities": ["text"]}
    else:
        prompt_dict = {"prompt": args.prompt, "modalities": ["image"]}

    outputs = list(
        omni.generate(
            prompts=prompt_dict,
            sampling_params_list=sampling_params,
        )
    )

    for req_output in outputs:
        custom = getattr(req_output, "_custom_output", {}) or {}

        if is_text_output:
            text = custom.get("text_output", "")
            if not text:
                text = getattr(req_output, "text", "") or ""
            print(f"[Response]\n{text}")
        else:
            images = getattr(req_output, "images", None) or []
            if not images:
                print("[Warning] No images generated.")
                continue
            for j, img in enumerate(images):
                save_path = os.path.join(args.output, f"show_o2_output_{j}.png")
                img.save(save_path)
                print(f"[Output] Saved {img.size[0]}x{img.size[1]} image to {save_path}")


if __name__ == "__main__":
    main()
