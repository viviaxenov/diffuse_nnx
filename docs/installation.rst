Installation
============

Requirements
------------

DiffuseNNX requires Python 3.11 or newer. The core package targets JAX
``>=0.11,<0.12`` and Flax ``>=0.12.8,<0.13``. Install the accelerator-specific
JAX build recommended by the JAX project for your CPU, GPU, or TPU platform.

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/viviaxenov/diffuse_nnx.git
   cd diffuse_nnx
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .

The core installation is intentionally small. Optional dependency groups can
be combined as needed:

.. code-block:: bash

   pip install -e '.[vae,eval,training]'
   pip install -e '.[torch,cloud]'
   pip install -e '.[docs,test]'

The available groups are ``vae``, ``eval``, ``training``, ``torch``, ``cloud``,
``docs``, and ``test``.

Verify the installation
-----------------------

Imports always use the canonical ``diffuse_nnx`` namespace:

.. code-block:: bash

   python -c "from diffuse_nnx.networks.transformers.dit_nnx import DiT; print(DiT)"
   diffuse-nnx --help

Pretrained assets
-----------------

Large pretrained assets are deliberately excluded from the wheel. DiffuseNNX
does not implicitly download them. Because the historical files are Python
pickles, they are opened only after a local SHA-256 digest matches a trusted
expected value.

Load a VAE checkpoint explicitly:

.. code-block:: python

   from flax import nnx
   from diffuse_nnx.networks.encoders.sd_vae import StabilityVAE

   vae = StabilityVAE.from_pretrained(
       "/secure/models/vae_trial1.pkl",
       expected_sha256="<64-character trusted digest>",
       rngs=nnx.Rngs(0, gaussian=1),
   )

Configuration-driven VAE setup accepts ``encoder.pretrained_path`` only when
``encoder.pretrained_sha256`` is also set.

For FID, set ``eval.inception_weights_path``. The trusted SHA-256 for the
historical Inception FID weights is
``4e030efa5bccac3222d975f658d1884f9e00fab24f2812082884539220b90d77``.
The digest can be supplied as ``eval.inception_weights_sha256`` when using a
different trusted file.

Cloud and experiment services
-----------------------------

Google Cloud Storage and Weights & Biases are optional and needed only by the
corresponding training workflows. Keep credentials in environment variables or
an untracked ``.env`` file. Local checkpoint storage works without GCS by
omitting the ``--bucket`` option.
