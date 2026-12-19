"""PATTERN/CLUSTER with feature-modulated (FM) pair attention, through train_nodes unchanged.

Run from the repository root with `python -m eigenformer.train_nodes_fm --fm-pair-dim 16 <train_nodes options>`. Every
train_nodes option keeps its meaning; --rank is the number of FM kernels. The only change is that the model is built
with attention="fm" and the FM options below, so data, loss, metric, checkpoint selection, resume and the no-test
rule are those of train_nodes. The FM settings are part of the model config, which is in the run identity and in
metadata.json. --conditioning is ignored by FM attention.
"""
import argparse
from functools import partial
import sys

from . import train_nodes
from .model import ModelConfig

ACTIVATIONS = ["soft-sqrt", "silu", "legacy-signed-sqrt"]


def fm_options(argv: list[str]) -> tuple[dict, list[str]]:
    """Split FM options from the train_nodes command line; returns (ModelConfig overrides, remaining argv)."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--fm-pair-dim", type=int, default=16)
    parser.add_argument("--fm-activation", choices=ACTIVATIONS, default="soft-sqrt")
    parser.add_argument("--fm-no-modulate", action="store_true")
    parser.add_argument("--fm-no-endpoint-degrees", action="store_true")
    parser.add_argument("--fm-no-pair-values", action="store_true")
    fm, rest = parser.parse_known_args(argv)
    overrides = {"attention": "fm", "fm_pair_dim": fm.fm_pair_dim, "fm_activation": fm.fm_activation,
                 "fm_modulate": not fm.fm_no_modulate, "fm_endpoint_degrees": not fm.fm_no_endpoint_degrees,
                 "fm_pair_values": not fm.fm_no_pair_values}
    return overrides, rest


def main():
    overrides, rest = fm_options(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    train_nodes.ModelConfig = partial(ModelConfig, **overrides)
    train_nodes.main()


if __name__ == "__main__":
    main()
