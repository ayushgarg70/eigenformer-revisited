"""Train full feature-modulated attention with the existing Peptides trainer."""
from functools import partial
import sys

from . import train_peptides
from .model import ModelConfig
from .train_nodes_fm import fm_options


def main():
    overrides, args = fm_options(sys.argv[1:])
    previous = sys.argv, train_peptides.ModelConfig
    try:
        sys.argv = [sys.argv[0], *args]
        train_peptides.ModelConfig = partial(ModelConfig, **overrides)
        train_peptides.main()
    finally:
        sys.argv, train_peptides.ModelConfig = previous


if __name__ == "__main__":
    main()
