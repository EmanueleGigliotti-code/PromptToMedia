import argparse
from pathlib import Path
import torch
from diffusers import TextToVideoSDPipeline, DPMSolverMultistepScheduler
import imageio
import numpy as np

def save_video(frames, out_path: str, fps: int = 16):
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Converti PIL images in numpy array
    video = [np.array(frame) for frame in frames]

    # Salva con imageio
    imageio.mimsave(out_path, video, fps=fps)
    print(f"[info] Video salvato in {out_path}")

def generate_video(
    prompt: str,
    out_path: str = "outputs/result.mp4",
    model: str = "damo-vilab/text-to-video-ms-1.7b",
    device: str = "auto",
    num_frames: int = 64,
    num_steps: int = 30,
    guidance_scale: float = 9.0,
    seed: int = 42,
    fps: int = 16,
):
    # Selezione device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[info] Caricamento pipeline {model} su {device} ({dtype})...")
    
    #Scheduler
    pipe = TextToVideoSDPipeline.from_pretrained(model, torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    #Ottimizzazione memoria
    pipe.enable_attention_slicing()  
    pipe.enable_model_cpu_offload()  
    
    # pipe = pipe.to(device)

    # Generatore per riproducibilità
    generator = torch.Generator(device).manual_seed(seed)

    print(f"[info] Generazione video: \"{prompt}\" ({num_frames} frame, {fps} fps)")
    result = pipe(
        prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        num_frames=num_frames,
        generator=generator
    )

    frames = result.frames[0]  # lista di immagini PIL
    save_video(frames, out_path, fps=fps)

def main():
    parser = argparse.ArgumentParser(description="Genera un video da testo.")
    parser.add_argument("--prompt", "-p", required=True, help="Prompt testuale.")
    parser.add_argument("--out", "-o", default="outputs/result.mp4", help="Percorso file video di output.")
    parser.add_argument("--model", default="damo-vilab/text-to-video-ms-1.7b", help="Nome modello HF.")
    parser.add_argument("--device", default="auto", choices=["auto","cpu","cuda"], help="Device: auto/cpu/cuda")
    parser.add_argument("--num_frames", type=int, default=64, help="Numero di frame generati.")
    parser.add_argument("--num_steps", type=int, default=30, help="Numero di passi di inferenza.")
    parser.add_argument("--guidance_scale", type=float, default=9.0, help="Guidance scale.")
    parser.add_argument("--seed", type=int, default=42, help="Seed randomico.")
    parser.add_argument("--fps", type=int, default=16, help="FPS del video.")
    args = parser.parse_args() 

    generate_video(
        prompt=args.prompt,
        out_path=args.out,
        model=args.model,
        device=args.device,
        num_frames=args.num_frames,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        fps=args.fps,
    )

    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
