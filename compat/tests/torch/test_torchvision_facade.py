"""Numerical contracts for the deployed torchvision transform facade."""

import unittest

import numpy as np
import torch
import jittor as jt
from torchvision.transforms.v2 import functional as F

from _helpers import capability as _test_capability


_DEVICES = [("cpu", 0)] + (
    [("cuda", 1)] if _test_capability.check_accelerator("cuda", backend=jt).enabled else []
)


class TestTorchvisionFacade(unittest.TestCase):

    def test_video_statistics_are_channel_first_and_preserve_input(self):
        from torchvision.transforms._transforms_video import NormalizeVideo
        from torchvision.transforms._functional_video import normalize

        pixels = np.arange(3 * 2 * 4 * 5, dtype=np.float32).reshape(3, 2, 4, 5)
        mean = [1., 3., 5.]
        std = [2., 4., 8.]
        expected = np.stack([(plane - m) / s for plane, m, s in zip(pixels, mean, std)])
        clip = torch.tensor(pixels.copy(), device="cpu")
        result = NormalizeVideo(mean, std)(clip)
        self.assertIsInstance(result, torch.Tensor)
        np.testing.assert_array_equal(result.numpy(), expected)
        np.testing.assert_array_equal(clip.numpy(), pixels)
        self.assertIs(normalize(clip, mean, std, inplace=True), clip)
        np.testing.assert_array_equal(clip.numpy(), expected)
        with self.assertRaises(ValueError):
            NormalizeVideo(mean, std)(clip[0])
        with self.assertRaises(TypeError):
            NormalizeVideo(mean, std)(pixels)
        with self.assertRaises(RuntimeError):
            NormalizeVideo([0., 1.], std)(clip)

    def test_video_center_crop_uses_frame_axes_and_rounds_half_to_even(self):
        from torchvision.transforms._transforms_video import CenterCropVideo
        from torchvision.transforms._functional_video import center_crop

        pixels = np.arange(2 * 3 * 7 * 9, dtype=np.float32).reshape(2, 3, 7, 9)
        clip = torch.tensor(pixels, device="cpu")
        for shape in (4, (2, 6)):
            result = CenterCropVideo(shape)(clip)
            height, width = (4, 4) if shape == 4 else shape
            self.assertIsInstance(result, torch.Tensor)
            np.testing.assert_array_equal(result.numpy(), pixels[:, :, 2:2 + height, 2:2 + width])
        np.testing.assert_array_equal(center_crop(clip, (7, 9)).numpy(), pixels)
        with self.assertRaises(ValueError):
            CenterCropVideo((7, 10))(clip)

    def test_color_crop_and_multidimensional_pad(self):
        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                gray = jt.array(np.arange(20, dtype=np.uint8).reshape(1, 4, 5))
                rgb = F.grayscale_to_rgb(gray)
                self.assertEqual(tuple(rgb.shape), (3, 4, 5))

                cropped = F.center_crop(rgb, (2, 3))
                self.assertEqual(tuple(cropped.shape), (3, 2, 3))

                video = rgb.unsqueeze(0)
                batched_video = F.resize(video.unsqueeze(0), (2, 3))
                self.assertEqual(tuple(batched_video.shape), (1, 1, 3, 2, 3))
                padded = F.pad(video, [0, 2, 0, 1, 0, 0, 0, 1])
                self.assertEqual(tuple(padded.shape), (2, 3, 5, 7))

                if name == "cuda":
                    jt.sync([rgb, batched_video, padded])
                    self.assertEqual(rgb.location(), "device")
                    self.assertEqual(batched_video.location(), "device")
                    self.assertEqual(padded.location(), "device")

                rgb_array = rgb.numpy()
                np.testing.assert_array_equal(
                    rgb_array, np.repeat(gray.numpy(), 3, axis=0))
                np.testing.assert_array_equal(cropped.numpy(), rgb_array[:, 1:3, 1:4])
                np.testing.assert_array_equal(padded[0, :, :4, :5].numpy(), rgb_array)
                self.assertEqual(float(padded[1].sum().item()), 0.0)


    def test_color_jitter_pil_and_tensor(self):
        from PIL import Image
        from torchvision.transforms import ColorJitter, Compose, ToTensor

        image = Image.new("RGB", (8, 6), (120, 60, 30))
        identity = ColorJitter(0, 0, 0, 0)
        self.assertIs(identity(image), image)

        darker = ColorJitter(brightness=(0.5, 0.5))(image)
        self.assertEqual(darker.size, image.size)
        self.assertEqual(darker.mode, image.mode)
        self.assertNotEqual(list(darker.getdata()), list(image.getdata()))

        warmer = ColorJitter(hue=(0.25, 0.25))(image)
        self.assertEqual(warmer.size, image.size)

        tensor = Compose([ColorJitter(0, 0, 0, 0), ToTensor()])(image)
        self.assertEqual(tuple(tensor.shape), (3, 6, 8))

        ones = torch.ones(3, 4, 5)
        halved = ColorJitter(brightness=(0.5, 0.5))(ones)
        np.testing.assert_allclose(halved.numpy(), np.full((3, 4, 5), 0.5), rtol=1e-6)

        with self.assertRaises(ValueError):
            ColorJitter(hue=0.7)


    def test_draw_bounding_boxes_and_box_convert(self):
        from PIL import Image
        from torchvision.ops import box_convert
        from torchvision.transforms.functional import pil_to_tensor
        from torchvision.utils import draw_bounding_boxes

        image = Image.new("RGB", (32, 24), (10, 20, 30))
        tensor = pil_to_tensor(image)
        boxes = torch.tensor([[4.0, 5.0, 10.0, 8.0]])
        converted = box_convert(boxes, "xywh", "xyxy")
        np.testing.assert_allclose(
            converted.numpy(), [[4.0, 5.0, 14.0, 13.0]], rtol=1e-6)
        drawn = draw_bounding_boxes(tensor, converted, colors="red", labels=["a"])
        self.assertEqual(tuple(drawn.shape), (3, 24, 32))
        self.assertIn("uint8", str(drawn.dtype))
        np.testing.assert_array_equal(
            drawn.numpy()[:, 5, 4], np.array([255, 0, 0], dtype=np.uint8))


    def test_normalize_single_value_broadcast_and_random_crop(self):
        from PIL import Image
        from torchvision.transforms import Compose, Normalize, RandomCrop, ToTensor

        image = Image.new("RGB", (12, 10), (128, 64, 32))
        crop = RandomCrop(8)
        cropped_pil = crop(image)
        self.assertEqual(cropped_pil.size, (8, 8))

        tensor_out = Compose([RandomCrop((6, 8)), ToTensor(), Normalize([0.5], [0.5])])(image)
        self.assertEqual(tuple(tensor_out.shape), (3, 6, 8))

        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                x = torch.ones((3, 6, 8), dtype=torch.float32, device=name) * 0.75
                y = Normalize([0.5], [0.5])(x)
                y_scalar = Normalize(0.5, 0.5)(x)
                c = RandomCrop((4, 5))(x)
                self.assertEqual(tuple(y.shape), (3, 6, 8))
                self.assertEqual(tuple(c.shape), (3, 4, 5))
                if name == "cuda":
                    jt.sync([y, y_scalar, c])
                    self.assertEqual(y.location(), "device")
                    self.assertEqual(c.location(), "device")
                np.testing.assert_allclose(y.cpu().numpy(), np.full((3, 6, 8), 0.5, dtype=np.float32), rtol=1e-6)
                np.testing.assert_allclose(y_scalar.cpu().numpy(), np.full((3, 6, 8), 0.5, dtype=np.float32), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
