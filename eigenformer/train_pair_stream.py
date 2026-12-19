"""Train FM with the residual pair stream using the existing ZINC trainer.

Takes the same arguments as eigenformer.train. The model class and its configuration are
swapped for the pair-stream versions, so run metadata records pair_stream = true.
"""
from . import train
from .pair_stream import PairStreamConfig, PairStreamEigenformer


def main():
    previous = train.ModelConfig, train.Eigenformer
    try:
        train.ModelConfig, train.Eigenformer = PairStreamConfig, PairStreamEigenformer
        train.main()
    finally:
        train.ModelConfig, train.Eigenformer = previous


if __name__ == "__main__":
    main()
