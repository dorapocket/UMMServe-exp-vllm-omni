# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
End-to-end offline inference for JanusFlow-1.3B.

Supports three modalities: text2img, img2text, text2text (no img2img).

Text-to-image (384x384, rectified flow):
    python end2end.py --prompt "A cute cat sitting on a windowsill"

Image understanding:
    python end2end.py --modality img2text \
        --prompt "Describe this image" --image photo.jpg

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

DEFAULT_MODEL = "/home/t-guoyuli/vllm-mot/baselines/models/JanusFlow-1.3B"


def parse_args():
    parser = argparse.ArgumentParser(
        description="JanusFlow-1.3B text-to-image / understanding / text chat via vLLM-Omni.",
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
        default="A cute and adorable baby fox with big brown eyes, autumn leaves in the background.",
        help="Text prompt (generation) or question (understanding / chat).",
    )
    parser.add_argument(
        "--image",
        nargs="+",
        metavar="PATH",
        default=None,
        help="Input image path(s) for img2text.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=".",
        help="Output directory to save generated images.",
    )

    # Generation parameters (output is fixed 384x384)
    parser.add_argument("--seed", type=int, default=12345, help="Random seed for deterministic results.")
    parser.add_argument("--num-steps", type=int, default=30, help="Number of rectified-flow steps.")
    parser.add_argument("--cfg-weight", type=float, default=2.0, help="Classifier-free guidance weight.")

    # Text generation parameters (for text2text / img2text)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max new tokens for text generation (text2text / img2text).",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Use sampling instead of greedy decoding for text generation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for text generation (with --do-sample).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p for text generation (with --do-sample).",
    )

    # Advanced
    parser.add_argument(
        "--cfg-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for CFG parallelism (cond/uncond branches).",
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
        "cfg_weight": args.cfg_weight,
        "batch_size": 1,
    }
    if is_text_output:
        extra_args["max_tokens"] = args.max_tokens
        extra_args["do_sample"] = args.do_sample
        extra_args["temperature"] = args.temperature
        extra_args["top_p"] = args.top_p

    sampling_params = OmniDiffusionSamplingParams(
        height=384,
        width=384,
        seed=args.seed,
        num_inference_steps=args.num_steps,
        extra_args=extra_args,
    )

    print(f"\n{'=' * 60}")
    print(f"JanusFlow-1.3B Configuration ({modality}):")
    print(f"  Model          : {args.model}")
    if not is_text_output:
        print("  Image size     : 384x384 (fixed)")
        print(f"  Steps          : {args.num_steps}")
        print(f"  CFG weight     : {args.cfg_weight}")
    if has_images:
        print(f"  Input images   : {args.image}")
    if is_text_output:
        print(f"  Max tokens     : {args.max_tokens}")
        print(f"  Do sample      : {args.do_sample}")
        if args.do_sample:
            print(f"  Temperature    : {args.temperature}")
            print(f"  Top-p          : {args.top_p}")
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
                save_path = os.path.join(args.output, f"janus_flow_output_{j}.png")
                img.save(save_path)
                print(f"[Output] Saved {img.size[0]}x{img.size[1]} image to {save_path}")


if __name__ == "__main__":
    main()
