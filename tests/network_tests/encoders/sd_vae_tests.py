"""Focused tests for explicit StabilityVAE checkpoint loading."""

from __future__ import annotations

import hashlib
import os
import pickle

from flax import nnx
import jax.numpy as jnp
import numpy as np
import pytest

from diffuse_nnx.networks.encoders.sd_vae import StabilityVAE


TINY_CONFIG = {
    "block_out_channels": (32,),
    "down_block_types": ("DownEncoderBlock2D",),
    "up_block_types": ("UpDecoderBlock2D",),
    "layers_per_block": 1,
    "latent_channels": 4,
    "sample_size": 8,
}


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_historical_checkpoint_round_trip(tmp_path):
    source = StabilityVAE(TINY_CONFIG, rngs=nnx.Rngs(0, gaussian=1))
    params = nnx.to_pure_dict(nnx.state(source.vae))
    checkpoint = tmp_path / "vae.pkl"
    checkpoint.write_bytes(pickle.dumps(params))

    restored = StabilityVAE.from_pretrained(
        checkpoint,
        expected_sha256=_digest(checkpoint),
        config=TINY_CONFIG,
        rngs=nnx.Rngs(2, gaussian=3),
    )
    image = jnp.zeros((1, 8, 8, 3), dtype=jnp.float32)

    expected = source.encode(image, sample_posterior=False)
    actual = restored.encode(image, sample_posterior=False)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_checkpoint_checksum_is_verified_before_unpickling(tmp_path):
    checkpoint = tmp_path / "not-a-pickle.pkl"
    checkpoint.write_bytes(b"untrusted")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        StabilityVAE.from_pretrained(
            checkpoint,
            expected_sha256="0" * 64,
            config=TINY_CONFIG,
        )


def test_checkpoint_structure_must_match_config(tmp_path):
    checkpoint = tmp_path / "wrong-params.pkl"
    checkpoint.write_bytes(pickle.dumps({}))

    with pytest.raises(ValueError, match="incompatible"):
        StabilityVAE.from_pretrained(
            checkpoint,
            expected_sha256=_digest(checkpoint),
            config=TINY_CONFIG,
        )


def test_encoded_moments_support_deterministic_and_explicit_random_sampling():
    encoder = StabilityVAE(
        TINY_CONFIG,
        encoded_pixels=True,
        rngs=nnx.Rngs(0, gaussian=1),
    )
    mean = jnp.ones((1, 2, 2, 4), dtype=jnp.float32)
    std = jnp.full_like(mean, 0.25)
    moments = jnp.concatenate((mean, std), axis=-1)

    deterministic = encoder.encode(moments, sample_posterior=False)
    first_sample = encoder.encode(
        moments, sample_posterior=True, rngs=nnx.Rngs(2, gaussian=3)
    )
    second_sample = encoder.encode(
        moments, sample_posterior=True, rngs=nnx.Rngs(4, gaussian=5)
    )

    np.testing.assert_allclose(deterministic, mean * encoder.config.scale_factor)
    assert not np.array_equal(first_sample, second_sample)


@pytest.mark.skipif(
    not (
        os.environ.get("DIFFUSE_NNX_VAE_CHECKPOINT")
        and os.environ.get("DIFFUSE_NNX_VAE_SHA256")
    ),
    reason=(
        "set DIFFUSE_NNX_VAE_CHECKPOINT and DIFFUSE_NNX_VAE_SHA256 to test "
        "a trusted real checkpoint"
    ),
)
def test_real_pretrained_vae_when_explicitly_configured():
    encoder = StabilityVAE.from_pretrained(
        os.environ["DIFFUSE_NNX_VAE_CHECKPOINT"],
        expected_sha256=os.environ["DIFFUSE_NNX_VAE_SHA256"],
        rngs=nnx.Rngs(0, gaussian=1),
    )
    latent = encoder.encode(
        jnp.zeros((1, 32, 32, 3), dtype=jnp.float32),
        sample_posterior=False,
    )

    assert latent.shape == (1, 4, 4, 4)
    assert np.isfinite(np.asarray(latent)).all()
