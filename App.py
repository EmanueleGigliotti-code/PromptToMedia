import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import cv2

from text_to_video import generate_video
from text_to_image import generate_image_sdxl
from text_to_audio import generate_audio

class TextToMediaApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Text-to-Media")
        self.root.geometry("800x650")

        # Prompt
        tk.Label(root, text="Prompt:").pack(pady=5)
        self.prompt_entry = tk.Text(root, height=4)
        self.prompt_entry.pack(fill='x', padx=10)

        # Tipo output
        tk.Label(root, text="Seleziona formato:").pack(pady=5)
        self.format_var = tk.StringVar(value="image")
        formats = [("Immagine", "image"), ("Video", "video"), ("Audio", "audio")]
        for text, val in formats:
            tk.Radiobutton(root, text=text, variable=self.format_var, value=val).pack(anchor='w', padx=20)

        # Bottone genera
        self.generate_btn = tk.Button(root, text="Genera", command=self.start_generation)
        self.generate_btn.pack(pady=10)

        # Barra di progresso
        self.progress = ttk.Progressbar(root, orient='horizontal', length=600, mode='determinate')
        self.progress.pack(pady=10)
        self.progress["value"] = 0

        # Frame output
        self.output_label = tk.Label(root)
        self.output_label.pack(expand=True)

        # Status
        self.status_label = tk.Label(root, text="", fg="blue")
        self.status_label.pack(pady=5)

    def start_generation(self):
        prompt = self.prompt_entry.get("1.0", "end").strip()
        if not prompt:
            messagebox.showwarning("Attenzione", "Inserisci un prompt!")
            return
        self.generate_btn.config(state="disabled")
        self.progress["value"] = 0
        self.status_label.config(text="Inizializzazione...")
        threading.Thread(target=self.generate_media, args=(prompt,)).start()

    def generate_media(self, prompt):
        output_type = self.format_var.get()
        try:
            self.update_progress(10, "Caricamento modello...")
            if output_type == "image":
                out_path = "outputs/result.png"
                generate_image_sdxl(prompt, out_path)
                self.update_progress(70, "Salvataggio immagine...")
                img = Image.open(out_path)
                img.thumbnail((600, 400))
                img_tk = ImageTk.PhotoImage(img)
                self.output_label.config(image=img_tk)
                self.output_label.image = img_tk
                self.update_progress(100, "Completato!")

            elif output_type == "video":
                out_path = "outputs/result.mp4"
                generate_video(prompt, out_path)
                self.update_progress(70, "Riproduzione video...")
                self.play_video(out_path)
                self.update_progress(100, "Completato!")

            elif output_type == "audio":
                out_path = "outputs/result.wav"
                generate_audio(prompt, out_path)
                self.output_label.config(text=f"Audio salvato in {out_path}")
                self.update_progress(100, "Completato!")

        except Exception as e:
            self.status_label.config(text="Errore durante la generazione")
            messagebox.showerror("Errore", str(e))
        finally:
            self.generate_btn.config(state="normal")

    def update_progress(self, value, text=""):
        self.progress["value"] = value
        self.status_label.config(text=text)
        self.root.update_idletasks()

    def play_video(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Errore", f"Impossibile aprire il video {path}")
            return

        def stream():
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                img.thumbnail((600, 400))
                imgtk = ImageTk.PhotoImage(img)
                self.output_label.config(image=imgtk)
                self.output_label.image = imgtk
                self.root.after(33, stream)
            else:
                cap.release()

        stream()

if __name__ == "__main__":
    root = tk.Tk()
    app = TextToMediaApp(root)
    root.mainloop()
