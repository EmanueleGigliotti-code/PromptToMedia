import argparse
from pathlib import Path
import torch
import soundfile as sf
from diffusers import StableAudioPipeline
import numpy as np
import soundfile as sf
from pathlib import Path
import numpy as np
import soundfile as sf
from pathlib import Path

def save_audio(audio_array, out_path: str, sample_rate: int = 44100):
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Converto PyTorch tensor in numpy
    if hasattr(audio_array, "cpu"):
        audio_numpy = audio_array.cpu().numpy()
    else:
        audio_numpy = audio_array

    # Converto in float32 se float16
    if audio_numpy.dtype == np.float16:
        audio_numpy = audio_numpy.astype(np.float32)

    # Se è stereo (2D), mantieni i canali
    if audio_numpy.ndim == 1:
        audio_to_save = audio_numpy
    elif audio_numpy.ndim == 2:
        audio_to_save = audio_numpy.T # stereo -> trasponi (2, num_samples) → (num_samples, 2)
    else:
        raise ValueError(f"Audio con shape {audio_numpy.shape} non supportato")

    # Normalizza tra -1 e 1
    max_val = np.max(np.abs(audio_to_save))
    if max_val > 1.0:
        audio_to_save = audio_to_save / max_val

    # Salva il file WAV
    sf.write(out_path, audio_to_save, sample_rate)
    print(f"[info] Audio salvato in {out_path}")

def generate_audio(
    prompt: str,
    out_path: str = "outputs/result.wav",
    model: str = "stabilityai/stable-audio-open-1.0",
    device: str = "auto",
    num_steps: int = 100,
    guidance_scale: float = 2.0,
    seed: int = 42,
):
    # Selezione device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[info] Caricamento pipeline {model} su {device} ({dtype})...")
    pipe = StableAudioPipeline.from_pretrained(model, torch_dtype=dtype)

    # Ottimizzazione memoria
    pipe.enable_attention_slicing()
    pipe = pipe.to(device)

    # Generatore per riproducibilità
    generator = torch.Generator(device).manual_seed(seed)

    print(f"[info] Generazione audio: \"{prompt}\"")
    result = pipe(
        prompt=prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator
)

    audio = result.audios[0]
    save_audio(audio, out_path, 44100)

def main():
    parser = argparse.ArgumentParser(description="Genera audio da testo con Stable Audio Open 1.0")
    parser.add_argument("--prompt", "-p", required=True, help="Prompt testuale in inglese")
    parser.add_argument("--out", "-o", default="outputs/result.wav", help="Percorso file audio di output")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_audio(
        prompt=args.prompt,
        out_path=args.out,
        device=args.device,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed
    )

    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()