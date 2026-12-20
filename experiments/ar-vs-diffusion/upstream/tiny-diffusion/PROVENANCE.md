# Provenance

Source: https://github.com/nathanrs/tiny-diffusion

Tag: `v2.0.0` (commit `667853bc829192637ef932692f32aa82b6f09b5a`)

License: MIT (see `LICENSE` in this folder).

The files `gpt.py`, `diffusion.py`, `visualize.py`, `README.md`, and `LICENSE`
are copied unchanged from that revision for reference. The experiment harness
imports its shared backbone and sampling rules from this design; it does not
import the upstream scripts directly because they load data and read
hyperparameters from module globals at import time.

Tiny Shakespeare `data.txt` is downloaded from the v2.0.0 release asset:

https://github.com/nathanrs/tiny-diffusion/releases/download/v2.0.0/data.txt

Expected SHA-256:
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
