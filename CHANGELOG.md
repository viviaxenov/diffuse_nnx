# Changelog

All notable changes to this project are documented here.

## 0.2.0.dev0 - Unreleased

### Added

- Modern `pyproject.toml` packaging with a `src/` layout, optional dependency
  groups, package resources, and the `diffuse-nnx` console command.
- Explicit local asset verification utilities using SHA-256.
- Checksum-verified external Inception FID weight loading. The large weight
  pickle remains outside built distributions.
- `StabilityVAE.from_pretrained()` for explicit, checksum-verified historical
  pickle loading, plus synthetic checkpoint and optional real-asset tests.

### Changed

- Runtime imports now use the canonical `diffuse_nnx.*` namespace.
- JAX and Flax compatibility ranges target JAX 0.11 and Flax 0.12.8.
- VAE construction no longer performs implicit network or filesystem loading;
  callers can construct random parameters or supply an explicit trusted asset.
- Encoded VAE posterior moments support deterministic means and caller-provided
  sampling RNGs.

### Security

- Pretrained pickle files are opened only after their local SHA-256 digest has
  matched a caller-provided or documented trusted digest.
