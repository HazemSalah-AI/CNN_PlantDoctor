import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from inference import load_model, predict_image, preprocess_image, validate_image


class UniformModel:
    class_names = ("first", "second", "third")

    def __call__(self, batch):
        return batch.new_zeros((len(batch), len(self.class_names)))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.photo = Path(temporary.name) / "leaf.png"
        Image.new("L", (50, 80), 128).save(self.photo)

    def test_grayscale_input(self):
        image = validate_image(self.photo)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(preprocess_image(image).shape, (1, 3, 224, 224))

    def test_bad_uploads(self):
        with self.assertRaises(FileNotFoundError):
            validate_image(self.photo.with_name("missing.png"))
        self.photo.write_bytes(b"bad data")
        with self.assertRaises(ValueError):
            validate_image(self.photo)
        text = self.photo.rename(self.photo.with_suffix(".txt"))
        with self.assertRaisesRegex(ValueError, "format"):
            validate_image(text)

    def test_low_confidence_and_top_k_limit(self):
        result = predict_image(self.photo, UniformModel(), top_k=20)
        self.assertEqual(len(result["top_k_predictions"]), 3)
        self.assertIn("Low confidence", result["status"])
        self.assertAlmostEqual(result["confidence"], 33.33)

    def test_invalid_top_k(self):
        for k in (0, -1, 2.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                predict_image(self.photo, UniformModel(), top_k=k)

    def test_missing_labels(self):
        checkpoint = self.photo.with_suffix(".pth")
        torch.save({}, checkpoint)
        with self.assertRaisesRegex(ValueError, "class_names"):
            load_model(checkpoint)

    def test_shipped_checkpoint(self):
        model = load_model()
        self.assertFalse(model.training)
        self.assertEqual(len(set(model.class_names)), 15)
        result = predict_image(self.photo, model)
        predictions = result["top_k_predictions"]
        self.assertEqual(len(predictions), 3)
        self.assertEqual(predictions[0]["class_name"], result["predicted_class"])
        scores = [p["confidence"] for p in predictions]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 100 for score in scores))
