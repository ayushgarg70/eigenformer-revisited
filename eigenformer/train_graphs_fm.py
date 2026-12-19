"""Train full feature-modulated attention with the existing superpixel trainer."""
from functools import partial
import sys

from . import train_graphs
from .model import ModelConfig
from .train_nodes_fm import fm_options


def main():
    overrides, args = fm_options(sys.argv[1:])
    previous = sys.argv, train_graphs.ModelConfig
    try:
        sys.argv = [sys.argv[0], *args]
        train_graphs.ModelConfig = partial(ModelConfig, **overrides)
        train_graphs.main()
    finally:
        sys.argv, train_graphs.ModelConfig = previous


if __name__ == "__main__":
    main()
