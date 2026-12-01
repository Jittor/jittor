"""Tests for torchcodec audio codec and torchvision IO/module transforms."""

import io
import math
from pathlib import Path
import sys
import tempfile
import unittest

import jittor as jt
import numpy as np
import torch


def _import_deployed_shim_pkg(pkg_name):
    """Import a shim resource package directly from the repository checkout."""
    stubs_root = str(
        Path(__file__).resolve().parents[2] / "shim" / "resources" / "stubs"
    )
    if stubs_root not in sys.path:
        sys.path.insert(0, stubs_root)
    return __import__(pkg_name, fromlist=["*"])


class TestTorchCodecCompat(unittest.TestCase):
    def setUp(self):
        self.torchcodec = _import_deployed_shim_pkg("torchcodec")
        from torchcodec.decoders import AudioDecoder, VideoDecoder
        from torchcodec.encoders import AudioEncoder

        self.AudioDecoder = AudioDecoder
        self.VideoDecoder = VideoDecoder
        self.AudioEncoder = AudioEncoder

    def test_video_decoder_exported_and_explicit(self):
        self.assertTrue(isinstance(self.VideoDecoder, type))
        with self.assertRaises(NotImplementedError):
            self.VideoDecoder(b"")

    def test_audio_encode_decode_wav_roundtrip_and_range(self):
        sr = 16000
        t = np.arange(sr // 2, dtype=np.float32) / float(sr)
        wave = 0.5 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
        tensor = torch.from_numpy(wave[None, :])

        buf = io.BytesIO()
        self.AudioEncoder(tensor, sample_rate=sr).to_file_like(buf, format="wav")
        raw = buf.getvalue()
        self.assertTrue(raw.startswith(b"RIFF"))

        # Decode from bytes, file path, file-like, and 1-D uint8 tensor
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone.wav"
            self.AudioEncoder(tensor, sample_rate=sr).to_file(wav_path)
            encoded_tensor = self.AudioEncoder(tensor, sample_rate=sr).to_tensor("wav")
            self.assertEqual(encoded_tensor.dtype, torch.uint8)

            for src in (raw, str(wav_path), io.BytesIO(raw), encoded_tensor):
                dec = self.AudioDecoder(src)
                self.assertEqual(dec.metadata.sample_rate, sr)
                self.assertEqual(dec.metadata.num_channels, 1)
                all_samples = dec.get_all_samples()
                self.assertEqual(all_samples.sample_rate, sr)
                self.assertEqual(tuple(all_samples.data.shape), (1, sr // 2))
                self.assertEqual(all_samples.data.dtype, torch.float32)
                np.testing.assert_allclose(
                    all_samples.data.numpy(), wave[None, :], atol=2e-4
                )

                empty = dec.get_samples_played_in_range(0, 0)
                self.assertEqual(empty.sample_rate, sr)
                self.assertEqual(tuple(empty.data.shape), (1, 0))

                mid = dec.get_samples_played_in_range(0.1, 0.25)
                self.assertEqual(tuple(mid.data.shape), (1, int(round(0.15 * sr))))
                np.testing.assert_allclose(
                    mid.data.numpy(),
                    wave[None, int(round(0.1 * sr)) : int(round(0.25 * sr))],
                    atol=2e-4,
                )

    def test_audio_channel_conversion_and_resampling(self):
        sr_in = 8000
        sr_out = 16000
        n = sr_in // 2
        t = np.arange(n, dtype=np.float32) / float(sr_in)
        ch0 = 0.4 * np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
        ch1 = 0.2 * np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
        stereo = torch.from_numpy(np.stack([ch0, ch1], axis=0))

        buf = io.BytesIO()
        self.AudioEncoder(stereo, sample_rate=sr_in).to_file_like(buf, format="wav")
        raw = buf.getvalue()

        dec = self.AudioDecoder(raw, sample_rate=sr_out, num_channels=1)
        samples = dec.get_all_samples()
        self.assertEqual(samples.sample_rate, sr_out)
        self.assertEqual(tuple(samples.data.shape), (1, sr_out // 2))
        t_out = np.arange(sr_out // 2, dtype=np.float32) / float(sr_out)
        expected = 0.3 * np.sin(2.0 * math.pi * 220.0 * t_out).astype(np.float32)
        # Interior away from filter edges matches closely
        np.testing.assert_allclose(
            samples.data.numpy()[0, 200:-200], expected[200:-200], atol=1e-2
        )


class TestTorchvisionIOAndModuleTransforms(unittest.TestCase):
    def setUp(self):
        self.tv = _import_deployed_shim_pkg("torchvision")

    def test_read_image_decode_image_and_clip_sequential_pipeline(self):
        from PIL import Image
        from torchvision.io import ImageReadMode, decode_image, read_image
        from torchvision.transforms import (
            CenterCrop,
            ConvertImageDtype,
            Normalize,
            RandomHorizontalFlip,
            Resize,
        )
        from torchvision.transforms.functional import InterpolationMode

        rng = np.random.RandomState(7)
        rgb = rng.randint(0, 256, size=(40, 60, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            img_path.write_bytes(png_bytes)

            t_read = read_image(str(img_path), mode=ImageReadMode.RGB)
            t_dec = decode_image(
                torch.from_numpy(np.frombuffer(png_bytes, dtype=np.uint8).copy()),
                mode=ImageReadMode.RGB,
            )
            self.assertEqual(tuple(t_read.shape), (3, 40, 60))
            self.assertEqual(t_read.dtype, torch.uint8)
            np.testing.assert_array_equal(t_read.numpy(), rgb.transpose(2, 0, 1))
            np.testing.assert_array_equal(t_dec.numpy(), t_read.numpy())

            gray = read_image(str(img_path), mode=ImageReadMode.GRAY)
            self.assertEqual(tuple(gray.shape), (1, 40, 60))
            self.assertEqual(gray.dtype, torch.uint8)

            # Exact CLIP run_clip.py Transform pipeline using nn.Sequential + jit.script
            mean = [0.48145466, 0.4578275, 0.40821073]
            std = [0.26862954, 0.26130258, 0.27577711]
            pipe = torch.nn.Sequential(
                Resize([32], interpolation=InterpolationMode.BICUBIC),
                CenterCrop(32),
                ConvertImageDtype(torch.float),
                Normalize(mean, std),
            )
            scripted = torch.jit.script(pipe)
            out = scripted(t_read)
            self.assertEqual(tuple(out.shape), (3, 32, 32))
            self.assertEqual(out.dtype, torch.float32)
            # Check uint8 was scaled to [0,1] before normalization (not [0,255]!)
            arr = out.numpy()
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertLess(float(np.abs(arr).max()), 10.0)

            flipped = RandomHorizontalFlip(p=1.0)(t_read)
            np.testing.assert_array_equal(flipped.numpy(), t_read.numpy()[:, :, ::-1])


if __name__ == "__main__":
    unittest.main()
