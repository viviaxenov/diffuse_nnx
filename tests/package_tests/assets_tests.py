import hashlib
from pathlib import Path
import pickle
import tempfile
import unittest

import jax
import jax.numpy as jnp

from diffuse_nnx.assets import verified_local_file
from diffuse_nnx.eval.inception import InceptionV3


class TestVerifiedAssets(unittest.TestCase):
    def test_verified_local_file_accepts_only_matching_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.bin"
            path.write_bytes(b"trusted")
            digest = hashlib.sha256(b"trusted").hexdigest()
            self.assertEqual(
                verified_local_file(
                    path, expected_sha256=digest, description="test asset"
                ),
                path.resolve(),
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verified_local_file(
                    path, expected_sha256="0" * 64, description="test asset"
                )

    def test_pretrained_inception_requires_explicit_weights(self):
        with self.assertRaisesRegex(ValueError, "weights_path"):
            InceptionV3(pretrained=True).init(
                jax.random.key(0), jnp.ones((1, 75, 75, 3)), train=False
            )

    def test_inception_rejects_non_mapping_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pkl"
            path.write_bytes(pickle.dumps([1, 2, 3]))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "parameter dictionary"):
                InceptionV3(
                    pretrained=True,
                    weights_path=str(path),
                    expected_sha256=digest,
                ).init(jax.random.key(0), jnp.ones((1, 75, 75, 3)), train=False)


if __name__ == "__main__":
    unittest.main()
