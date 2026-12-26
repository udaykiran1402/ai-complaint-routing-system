"""Bounded, local multimodal intake for the complaint dashboard.

Image OCR reads written labels/notes, not arbitrary scene content.
Whisper models run locally on CPU; model download is a one-time setup step.
"""
from io import BytesIO
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import wave
import numpy as np

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

MAX_MEDIA_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_RECORDING_SECONDS = 120
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def validate_media(data, filename, kind):
    if not data or len(data) > MAX_MEDIA_BYTES:
        raise ValueError("Upload a nonempty file of at most 20 MB.")
    suffix = Path(filename).suffix.lower()
    allowed = {"Image": IMAGE_EXTENSIONS, "Audio": AUDIO_EXTENSIONS, "Video": VIDEO_EXTENSIONS}
    if suffix not in allowed.get(kind, set()):
        raise ValueError("Unsupported file type.")
    return suffix


def load_image(data):
    if not data or len(data) > MAX_MEDIA_BYTES:
        raise ValueError("Upload a nonempty image of at most 20 MB.")
    try:
        with Image.open(BytesIO(data)) as pic:
            if pic.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Image must be JPEG, PNG or WebP.")
            if pic.width * pic.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds the 20 megapixel limit.")
            image = ImageOps.exif_transpose(pic)
            image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
            if "A" in image.getbands() or "transparency" in image.info:
                base = Image.new("RGBA", image.size, "white")
                base.alpha_composite(image.convert("RGBA"))
                image = base.convert("RGB")
            else:
                image = image.convert("RGB")
            return image.copy()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not read a valid image.") from exc


def image_to_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def ocr_image(data, language="eng"):
    image = load_image(data)
    executable = shutil.which("tesseract")
    if not executable:
        raise RuntimeError("Tesseract OCR is not installed.")
    if language not in {"eng", "tel", "hin", "eng+tel", "eng+hin"}:
        raise ValueError("Unsupported OCR language.")
    gray = ImageOps.autocontrast(image.convert("L"))
    try:
        process = subprocess.run([executable, "stdin", "stdout", "-l", language, "--psm", "11"],
                                 input=image_to_bytes(gray), capture_output=True,
                                 timeout=45, check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("OCR timed out. Try a smaller or clearer image.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("OCR failed: " + exc.stderr.decode("utf-8", "replace").strip()[:240]) from exc
    except OSError as exc:
        raise RuntimeError("Could not start Tesseract OCR.") from exc
    return process.stdout.decode("utf-8", "replace").strip()[:3000]


def normalize_recording(data, filename, kind, directory):
    """Decode only audio, limiting decoded duration and output size."""
    suffix = validate_media(data, filename, kind)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is not installed.")
    source = Path(directory) / ("recording" + suffix)
    target = Path(directory) / "audio.wav"
    source.write_bytes(data)
    try:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-i", str(source),
                        "-map", "0:a:0", "-t", str(MAX_RECORDING_SECONDS),
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-vn", "-threads", "1", "-y", str(target)],
                       capture_output=True, timeout=35, check=True)
        if target.stat().st_size < 100:
            raise ValueError("No usable speech track found.")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not decode an audio track from the recording.") from exc
    return target


def load_whisper():
    from faster_whisper import WhisperModel
    # Multilingual Whisper tiny, quantized for CPU. Hugging Face model files
    # are cached after the initial download; no remote inference calls.
    return WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=1, num_workers=1)


def transcribe_recording(model, data, filename, kind, english=True):
    with tempfile.TemporaryDirectory(prefix="complaint-media-") as folder:
        target = normalize_recording(data, filename, kind, folder)
        # FFmpeg already decoded the source. Pass a 16 kHz float32 waveform
        # directly to Whisper, avoiding a second decode and PyAV API changes.
        with wave.open(str(target), "rb") as audio_file:
            if (audio_file.getnchannels(), audio_file.getsampwidth(), audio_file.getframerate()) != (1, 2, 16000):
                raise RuntimeError("Unexpected normalized audio format.")
            waveform = np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        segments, info = model.transcribe(waveform, beam_size=2,
                                          task="translate" if english else "transcribe",
                                          vad_filter=True, condition_on_previous_text=False)
        extracted = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()[:3000]
        return {"text": extracted, "language": info.language, "translated": english}


def synthetic_image():
    image = Image.new("RGB", (1100, 450), "white")
    d = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 58)
        small = ImageFont.truetype("DejaVuSans.ttf", 42)
    except OSError:
        font = ImageFont.load_default(size=58)
        small = ImageFont.load_default(size=42)
    d.text((45, 35), "DEMO COMPLAINT", fill="#172b4d", font=font)
    d.text((45, 155), "Water supply has been disrupted", fill="black", font=small)
    d.text((45, 225), "in our colony for three days.", fill="black", font=small)
    d.text((45, 325), "Please restore the water supply.", fill="black", font=small)
    return image_to_bytes(image)


def synthetic_audio():
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if not executable:
        raise RuntimeError("Synthetic audio generator is unavailable.")
    with tempfile.TemporaryDirectory(prefix="complaint-demo-") as folder:
        target = Path(folder) / "sample.wav"
        subprocess.run([executable, "-s", "135", "-v", "en-us", "-w", str(target),
                        "Water supply has been disrupted in our colony for three days. Please restore the water supply."],
                       capture_output=True, timeout=15, check=True)
        return target.read_bytes()

