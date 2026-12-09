.. _installation:

Installation
============

Python Package
--------------
FlashInfer is available as a Python package, built on top of `PyTorch <https://pytorch.org/>`_ to
easily integrate with your Python applications.

Prerequisites
^^^^^^^^^^^^^

- OS: Linux with glibc (x86_64 or aarch64). musl-based distributions such as
  Alpine are not supported: PyTorch does not publish wheels for them.

- Python: 3.11, 3.12, 3.13, 3.14

- CUDA: 12.9, 13.0, 13.4, 13.5 (PyTorch nightly)

.. note::
   FlashInfer strives to follow PyTorch's supported CUDA versions plus the latest CUDA release.
   CUDA 13.4 and 13.5 wheels are built with the preview toolkit and PyTorch nightly;
   runtime CI currently covers CUDA 12.9 and 13.0.

Quick Start
^^^^^^^^^^^

The easiest way to install FlashInfer is via pip. Please note that the package currently used by FlashInfer is named ``flashinfer-python``, not ``flashinfer``.

.. code-block:: bash

    pip install flashinfer-python

Package Options
"""""""""""""""

FlashInfer provides three packages:

- **flashinfer-python**: Core package that compiles/downloads kernels on first use

  Release wheels on PyPI leave out the kernel sources of the experimental features under ``flashinfer.experimental`` to stay under PyPI's file size limit; those features need a nightly wheel from https://flashinfer.ai/whl or an install from source.

- **flashinfer-cubin**: Pre-compiled kernel binaries for all supported GPU architectures
- **flashinfer-jit-cache**: CUDA-specific shim that installs architecture-specific pre-built kernel providers

**For faster initialization and offline usage**, install the optional packages to have most kernels pre-compiled:

.. code-block:: bash

    pip install flashinfer-python
    flashinfer download-kernels

This reduces compilation and downloading overhead at runtime.
``flashinfer download-kernels`` installs the ``flashinfer-cubin`` and
``flashinfer-jit-cache`` wheels that match the installed ``flashinfer-python``
version and the CUDA version of the installed PyTorch. By default it installs
pre-built kernels for every supported GPU architecture (several GB); pass
``--mode minimal`` to install the jit-cache provider only for the visible GPUs,
or ``--sm`` (for example ``--sm sm90a``, repeatable) to choose architectures
explicitly. See :doc:`cli` for all options, and :ref:`upgrading` before
upgrading an existing installation.


.. _upgrading:

Upgrading
^^^^^^^^^

The pre-built kernel wheels are tied to one exact ``flashinfer-python``
version, and upgrading ``flashinfer-python`` does not upgrade them. Re-install
them after every upgrade:

.. code-block:: bash

    pip install -U flashinfer-python
    flashinfer download-kernels   # same --mode / --sm options as the first install

Until you do, FlashInfer logs a warning at import (``Ignoring incompatible
flashinfer-cubin package`` / ``flashinfer-jit-cache package``) and ignores the
old wheels: cubins are downloaded on demand and kernels are JIT-compiled, as if
the wheels were not installed. Results stay correct, but first calls are slow
again and offline machines can fail to load kernels. Set
``FLASHINFER_DISABLE_VERSION_CHECK=1`` only if you intentionally mix versions.

**flashinfer-cubin moved off PyPI.** ``flashinfer-cubin`` 0.6.13 was the last
release published to PyPI; newer releases are only on the FlashInfer wheel
index, https://flashinfer.ai/whl. Because PyPI still serves 0.6.13, these
commands silently install a stale wheel that FlashInfer then ignores:

- ``pip install flashinfer-cubin`` or ``pip install -U flashinfer-cubin`` without
  ``--index-url https://flashinfer.ai/whl``
- a ``requirements.txt`` or lock file that resolves ``flashinfer-cubin`` from
  PyPI

Use ``flashinfer download-kernels``, which picks the right index and pins the
matching version, or pin it yourself:
``pip install flashinfer-cubin==<flashinfer-python version> --index-url https://flashinfer.ai/whl``.
``flashinfer-jit-cache`` was never published to PyPI; it is served from the
CUDA-specific index (for example https://flashinfer.ai/whl/cu130).

Run ``flashinfer show-config`` to compare the installed ``flashinfer-cubin``
and ``flashinfer-jit-cache`` versions with ``flashinfer-python``.


.. _install-from-source:

Install from Source
^^^^^^^^^^^^^^^^^^^

Install from source to try out the latest features in the main branch, to
customize the library, or to develop FlashInfer. The steps below use Ubuntu
24.04, Python 3.11 (the version in ``.python-version``) and CUDA 13.0; adapt
them to any combination listed in `Prerequisites`_.

A source build also needs:

- A CUDA Toolkit, including ``nvcc``. A GPU driver alone is not enough.
- About 25 GB of disk for the toolkit, PyTorch, CUDA wheels and the build.
  Builds also use a lot of RAM; see ``MAX_JOBS`` below.

1. Install system packages:

   .. code-block:: bash

       sudo apt-get update
       sudo apt-get install -y --no-install-recommends \
           build-essential ca-certificates curl git git-lfs jq patchelf wget

   ``build-essential`` provides the host C/C++ compiler used alongside
   ``nvcc``, and ``patchelf`` is used by the build backend to fix up
   shared-library paths.

2. Create a Python environment. One way is `uv <https://docs.astral.sh/uv/>`_,
   which can download any supported Python version:

   .. code-block:: bash

       curl -LsSf https://astral.sh/uv/install.sh | sh
       source "$HOME/.local/bin/env"   # put uv on PATH in the current shell
       uv venv --seed --python 3.11 ~/.venvs/flashinfer
       source ~/.venvs/flashinfer/bin/activate

   ``--seed`` installs ``pip``, which the later steps use. A conda environment,
   or a virtual environment created from a supported system Python, works as
   well.

3. Clone the FlashInfer repository:

   .. code-block:: bash

       git clone https://github.com/flashinfer-ai/flashinfer.git --recursive
       cd flashinfer

   If you cloned without ``--recursive``, fetch the submodules with
   ``git submodule update --init --recursive``.

4. Install PyTorch from the index that matches your CUDA Toolkit, so that later
   installs do not replace it with a build for another CUDA version:

   .. code-block:: bash

       python -m pip install --upgrade "pip>=24" "setuptools>=77"
       # CUDA 13.0; for CUDA 12.9 use https://download.pytorch.org/whl/cu129
       python -m pip install torch --index-url https://download.pytorch.org/whl/cu130

   Check the PyTorch and CUDA versions with:

   .. code-block:: bash

       python -c "import torch; print(torch.__version__, torch.version.cuda)"

5. Set build options:

   .. code-block:: bash

       export FLASHINFER_CUDA_ARCH_LIST="8.9"  # your GPU's compute capability; see below
       export BUILD_NIXL_EP=0                  # skip the NIXL-EP transport
       export BUILD_NCCL_EP=0                  # skip the NCCL-EP transport
       export MAX_JOBS=4                       # limit parallel compile jobs to save RAM

   - ``FLASHINFER_CUDA_ARCH_LIST`` sets which GPU architectures kernels are
     compiled for. Without it, FlashInfer compiles for the GPUs it can see, so
     it must be set on a machine with no GPU. Use ``8.6`` for RTX 30 series,
     ``8.9`` for RTX 40 series and ``12.0f`` for RTX 50 series; list several
     separated by spaces. ``nvidia-smi --query-gpu=compute_cap --format=csv``
     prints the value for your card.
   - ``BUILD_NIXL_EP=0`` and ``BUILD_NCCL_EP=0`` skip the expert-parallel
     transports. Set both explicitly: they take precedence over the legacy
     ``BUILD_NVEP`` alias. These transports target multi-GPU datacenter
     systems, and leaving them on adds build-time dependencies that consumer
     setups usually lack.
   - Raise ``MAX_JOBS`` if you have plenty of RAM; lower it if the build is
     killed for running out of memory.

6. Install FlashInfer:

   .. code-block:: bash

       python -m pip install -v .

   **For development**, install the runtime, build and test dependencies while
   keeping the installed ``torch``, then install in editable mode. Use the
   ``cuda-python`` version that matches your toolkit:

   .. code-block:: bash

       python -c 'import torch; print("torch==" + torch.__version__.split("+")[0])' > /tmp/torch-pin.txt
       # CUDA 13.0; for CUDA 12.9 use "cuda-python==12.9" and "nvidia-cutlass-dsl==4.8.0"
       python -m pip install -c /tmp/torch-pin.txt \
           -r requirements.txt \
           -r requirements-test.txt \
           "cuda-python==13.0" \
           "nvidia-cutlass-dsl[cu13]==4.8.0" \
           build wheel pytest pytest-xdist responses scipy
       python -m pip install --no-build-isolation -e . -v

   .. note::
      This version of the guide pins ``nvidia-cutlass-dsl`` to 4.8.0, the
      version CI used when it was written. ``requirements.txt`` accepts newer
      releases, which some tests may not support yet. To match CI, use the
      ``ci_image_specifier`` for ``nvidia-cutlass-dsl`` in
      ``ci/cuda-versions.json``.

   ``--no-build-isolation`` keeps pip from resolving build dependencies such
   as ``torch`` from PyPI, which could pull in a build for a different CUDA
   version.

   .. note::
      When using ``--no-build-isolation``, pip does not automatically install build
      dependencies. FlashInfer requires ``setuptools>=77``. If you encounter an error
      like ``AttributeError: module 'setuptools.build_meta' has no attribute
      'prepare_metadata_for_build_editable'``, upgrade pip and setuptools first:

      .. code-block:: bash

          python -m pip install --upgrade pip setuptools

   Then check the installation as described in `Verify Installation`_.

7. (Optional) Build optional packages:

   Build ``flashinfer-cubin``:

   .. code-block:: bash

       python -m build --no-isolation --wheel flashinfer-cubin
       python -m pip install flashinfer-cubin/dist/*.whl

   Build one JIT-cache provider for the target GPU, then build a shim that
   depends on that provider. The example below builds an SM90a provider; both
   wheels must use the same version settings:

   .. code-block:: bash

       export FLASHINFER_JIT_CACHE_PROVIDER_ARCH=9.0a
       python -m build --no-isolation --wheel flashinfer-jit-cache-provider

       export FLASHINFER_JIT_CACHE_PROVIDER_ARCHS="9.0a"
       python -m build --no-isolation --wheel flashinfer-jit-cache

       python -m pip install \
           flashinfer-jit-cache-provider/dist/*.whl \
           flashinfer-jit-cache/dist/*.whl


Install Nightly Build
^^^^^^^^^^^^^^^^^^^^^^

Nightly builds are available for testing the latest features:

.. code-block:: bash

    pip install -U --pre flashinfer-python --index-url https://flashinfer.ai/whl/nightly/ --no-deps # Install the nightly package from custom index, without installing dependencies
    pip install flashinfer-python  # Install flashinfer-python's dependencies from PyPI
    flashinfer download-kernels --nightly  # Optional: matching nightly flashinfer-cubin and flashinfer-jit-cache wheels

Verify Installation
^^^^^^^^^^^^^^^^^^^

After installation, verify that FlashInfer is correctly installed and configured:

.. code-block:: bash

    flashinfer show-config

This command displays:

- FlashInfer version and installed packages (flashinfer-python, flashinfer-cubin, flashinfer-jit-cache)
- PyTorch and CUDA version information
- Environment variables and artifact paths
- Downloaded cubin status and module compilation status
