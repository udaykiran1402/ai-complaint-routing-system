import io
import shutil
import tempfile
import unittest
import wave
from types import SimpleNamespace
import numpy as np
from PIL import Image

from src.triage.media import (validate_media, load_image, ocr_image, synthetic_image,
                              normalize_recording, image_to_bytes, transcribe_recording)

class MediaTests(unittest.TestCase):
    def test_image_decode(self):
        image = load_image(synthetic_image())
        self.assertEqual(image.format, None)
        self.assertEqual(image.mode, "RGB")

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            load_image(b"not an image")

    def test_extension_validation(self):
        self.assertEqual(validate_media(b"example", "voice.wav", "Audio"), ".wav")
        with self.assertRaises(ValueError):
            validate_media(b"example", "voice.exe", "Audio")

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract not installed")
    def test_real_ocr(self):
        text = ocr_image(synthetic_image()).lower()
        self.assertIn("water supply has been disrupted", text)
        self.assertIn("three days", text)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
    def test_real_audio_decode(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b"\x00\x00" * 8000)
        with tempfile.TemporaryDirectory() as folder:
            result = normalize_recording(stream.getvalue(), "sample.wav", "Audio", folder)
            with wave.open(str(result), "rb") as wav:
                self.assertEqual(wav.getframerate(), 16000)
                self.assertEqual(wav.getnchannels(), 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
    def test_whisper_waveform_interface(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b"\x00\x01" * 8000)
        test = self
        class RecordingModel:
            def transcribe(self, audio, **kwargs):
                test.assertIsInstance(audio, np.ndarray)
                test.assertEqual(audio.dtype, np.float32)
                test.assertEqual(audio.shape, (16000,))
                test.assertGreater(float(np.max(audio)), 0.0)
                test.assertEqual(kwargs["task"], "translate")
                return [SimpleNamespace(text="Sample transcript")], SimpleNamespace(language="en")
        result = transcribe_recording(RecordingModel(), stream.getvalue(), "sample.wav", "Audio")
        self.assertEqual(result["text"], "Sample transcript")

if __name__ == "__main__":
    unittest.main()

