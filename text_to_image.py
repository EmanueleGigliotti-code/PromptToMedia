import argparse
from pathlib import Path
from typing import Optional
import torch
import math
from diffusers import StableDiffusionXLPipeline

def _multiplo_di_8(x):
    return int(math.ceil(x / 8.0) * 8)

def load_pipeline_sdxl(model_name: str, device: str, torch_dtype):
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_name,
        torch_dtype=torch_dtype
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.enable_model_cpu_offload()  # sposta layer non attivi in CPU
    return pipe

def generate_image_sdxl(
    prompt: str,
    out_path: str,
    model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    device: str = "auto",
    width: int = 640,
    height: int = 640,
    num_steps: int = 40,
    guidance_scale: float = 9,
    seed: Optional[int] = None
):
    # Selezione device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    # Dimensioni multiple di 8
    width = _multiplo_di_8(width)
    height = _multiplo_di_8(height)

    print(f"[info] device={device} torch_dtype={torch_dtype} model={model}")
    pipe = load_pipeline_sdxl(model, device, torch_dtype)

    # Generatore per riproducibilità
    generator = None
    if seed is not None:
        try:
            generator = torch.Generator(device).manual_seed(seed)
        except Exception:
            generator = torch.Generator("cpu").manual_seed(seed)

    print(f"[info] Generating image: \"{prompt}\" ({width}x{height}), steps={num_steps}, guidance={guidance_scale})")
    result = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator
    )
    image = result.images[0]

    # Salvataggio
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    print(f"Immagine salvata - {out_path}")
    return out_path

def main():
    parser = argparse.ArgumentParser(prog="text_to_image.py", description="Genera immagini da testo.")
    parser.add_argument("--prompt", "-p", required=True, help="Prompt testuale.")
    parser.add_argument("--out", "-o", default="outputs/result.png", help="Percorso file immagine di output.")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0", help="Nome modello HF.")
    parser.add_argument("--device", default="auto", choices=["auto","cpu","cuda"], help="Device: auto/cpu/cuda")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--guidance_scale", type=float, default=9)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    generate_image_sdxl(
        prompt=args.prompt,
        out_path=args.out,
        model=args.model,
        device=args.device,
        width=args.width,
        height=args.height,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed
    )

    torch.cuda.empty_cache()
    
if __name__ == "__main__":
    main()
