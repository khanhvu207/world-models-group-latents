# Learning Abstract World Models with a Group-Structured Latent Space

This repository contains the source code for the paper ["Learning Abstract World Models with a Group-Structured Latent Space" by Delliaux et al. 2025](https://arxiv.org/abs/2506.01529). The code is organized into several directories, each containing experiments related to different environments.

## Getting started

To get started with the code, you need to clone the repository and install the required dependencies. The code is designed to be run with Python 3.8 or later.

To clone the repository:

```bash
git clone https://github.com/khanhvu207/world-models-group-latents.git
```

Then, navigate to the repository and install the required dependencies:

```bash
cd world-models-group-latents
python -m venv venv
source venv/bin/activate
pip install -e .
```

Optionally, you can install the development dependencies:

```bash
pip install -e ".[dev]"
```

## Experiments

The following directories contain the source code for the experiments:

- [src/experiments/torus](src/experiments/torus): Experiments related to the `torus` environment.
- [src/experiments/minigrid](src/experiments/minigrid): Experiments related to the `minigrid` environment.
- [src/experiments/vizdoom](src/experiments/vizdoom): Experiments related to the `vizdoom` environment.

## Citations

```bibtex
@misc{delliaux2025learningabstractworldmodels,
      title={Learning Abstract World Models with a Group-Structured Latent Space}, 
      author={Thomas Delliaux and Nguyen-Khanh Vu and Vincent François-Lavet and Elise van der Pol and Emmanuel Rachelson},
      year={2025},
      eprint={2506.01529},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2506.01529}, 
}
```
