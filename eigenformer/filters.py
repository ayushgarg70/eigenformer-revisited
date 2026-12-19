"""The learned spectral filters of a trained run: their curves, and how far they are from low-degree polynomials.

    python -m eigenformer.filters curves runs/zinc/static-cheb-bn-500k/seed0 curves.json
    python -m eigenformer.filters fit runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw
    python -m eigenformer.filters project runs/zinc/static-raw-ln-127k/seed0 --raw-dir data/zinc/raw

The run folder is the --output of a trainer: metadata.json and best.pt.

- **curves** evaluates every filter on 201 evenly spaced eigenvalues in [0, 2] and writes them as
  layer x channel x grid. No data is read.
- **fit** fits polynomials of degree 1 to 4 to every filter by least squares over the eigenvalues of the
  validation graphs, each graph's eigenvalues counted once, and prints the share of the filters' variance each
  degree leaves unexplained:

      sum over filters of residual variance after the fit / sum over filters of total variance

  A share of zero at degree 1 means every filter is a straight line in the eigenvalue.

- **project** (ZINC) replaces every filter network by its least-squares straight line over the eigenvalues of
  the training graphs, without further training, and prints the validation MAE before and after. It measures
  how much the departure of the filters from straight lines matters to the predictions.

A static model has one filter per head and layer. A feature-modulated model has one bank of filters per layer,
shared by its heads. fit reads the validation split; project reads the training and validation splits.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

from . import evaluate, train
from .model import ModelConfig, filter_inputs

DEGREES = (1, 2, 3, 4)
GRID = torch.linspace(0, 2, 201, dtype=torch.float64)


def chebyshev_design(values: torch.Tensor, degree: int) -> torch.Tensor:
    """Chebyshev polynomials T_0..T_degree of (eigenvalue - 1): a well-conditioned basis for the polynomial fit."""
    t = values.clamp(0, 2) - 1
    terms = [torch.ones_like(t), t]
    for _ in range(2, degree + 1):
        terms.append(2 * t * terms[-1] - terms[-2])
    return torch.stack(terms[:degree + 1], -1)


def filter_values(model, config: ModelConfig, values: torch.Tensor) -> list[torch.Tensor]:
    """Per layer, a (len(values), channels) matrix of filter outputs at the given eigenvalues."""
    out = []
    with torch.no_grad():
        for layer in model.layers:
            attention = layer.attention
            f = attention.filter(filter_inputs(values, config)).double()
            if config.attention == "fm":
                out.append(f)  # the bank shared by the heads
            else:
                f = f.view(-1, config.heads, config.filter_rank)
                if config.conditioning == "static":
                    mixture = attention.mixture_logits.softmax(-1).double()
                    out.append(torch.einsum("hr,vhr->vh", mixture, f))
                else:
                    out.append(f.reshape(-1, config.heads * config.filter_rank))
    return out


def unexplained(filters: torch.Tensor, values: torch.Tensor) -> dict[int, float]:
    """Share of variance left by a least-squares polynomial fit of each degree, pooled over the columns of filters."""
    total = ((filters - filters.mean(0)) ** 2).mean(0).sum().item()
    shares = {}
    for degree in DEGREES:
        design = chebyshev_design(values, degree)
        coefficients = torch.linalg.lstsq(design, filters).solution
        residual = ((filters - design @ coefficients) ** 2).mean(0).sum().item()
        shares[degree] = residual / max(total, 1e-30)
    return shares


class AffineFilter(torch.nn.Module):
    """Stands in for a filter network: a straight line in the eigenvalue for every output channel."""

    def __init__(self, coefficients: torch.Tensor, raw_input: bool):
        super().__init__()
        self.register_buffer("coefficients", coefficients.float())  # (2, channels): intercept and slope at lambda - 1
        self.raw_input = raw_input

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # The raw input is the eigenvalue itself; the second Chebyshev feature is T_1 = eigenvalue - 1.
        t = features[..., 0] - 1 if self.raw_input else features[..., 1]
        return self.coefficients[0] + t[..., None] * self.coefficients[1]


def project(model, config: ModelConfig, values: torch.Tensor) -> None:
    """Replace every filter network, in place, by its least-squares straight line over the given eigenvalues."""
    if config.attention != "fm" and (config.conditioning != "static" or config.filter_rank != 1 or config.content_attention):
        raise ValueError("The projection covers feature-modulated models and static models with one filter per head")
    t = values.double() - 1
    design = torch.stack([torch.ones_like(t), t], -1)
    raw_input = config.filter_family == "affine" or config.filter_basis == "raw"
    for layer in model.layers:
        with torch.no_grad():
            outputs = torch.cat([layer.attention.filter(filter_inputs(chunk, config)) for chunk in values.float().split(16384)])
        coefficients = torch.linalg.lstsq(design, outputs.double(), driver="gelsd").solution
        layer.attention.filter = AffineFilter(coefficients, raw_input)


def load(run: Path):
    metadata = json.loads((run / "metadata.json").read_text())
    model = evaluate.build_model(metadata)
    if not hasattr(model, "layers") or metadata["model"].get("pair_stream"):
        sys.exit("This model keeps a pair state between layers; its filters are not covered here")
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    settings = {k: v for k, v in metadata["model"].items() if k != "pair_stream"}
    return metadata, model, ModelConfig(**settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    curves = commands.add_parser("curves", help="Write the filter curves on a grid")
    curves.add_argument("run", type=Path)
    curves.add_argument("output", type=Path)
    fit = commands.add_parser("fit", help="Print the variance polynomial fits leave unexplained")
    fit.add_argument("run", type=Path)
    fit.add_argument("--raw-dir", type=Path, required=True)
    projection = commands.add_parser("project", help="Validation MAE with every filter replaced by a straight line (ZINC)")
    projection.add_argument("run", type=Path)
    projection.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    metadata, model, config = load(args.run)
    if args.command == "curves":
        layers = [layer.T.tolist() for layer in filter_values(model, config, GRID.float())]
        args.output.write_text(json.dumps({"grid": GRID.tolist(), "curves": layers}) + "\n")
        print(f"{len(layers)} layers x {len(layers[0])} channels x {len(GRID)} eigenvalues written to {args.output}")
        return
    if args.command == "project":
        if evaluate.family(metadata)[0] != "zinc":
            sys.exit("The projection is implemented for the ZINC models")
        graphs = evaluate.load_split(metadata, args.raw_dir, "val")
        with torch.no_grad():
            before = evaluate.score(model, metadata, graphs)
        training = torch.cat([graph.eigenvalues for graph in train.load_zinc(args.raw_dir, "train")])
        project(model, config, training)
        with torch.no_grad():
            after = evaluate.score(model, metadata, graphs)
        print(f"{len(training)} training eigenvalues; validation MAE {before:.6f} before, {after:.6f} after; "
              f"change {after - before:+.6f}")
        return
    graphs = evaluate.load_split(metadata, args.raw_dir, "val")
    values = torch.cat([graph.eigenvalues for graph in graphs]).double()
    filters = torch.cat(filter_values(model, config, values.float()), dim=1)
    shares = unexplained(filters, values)
    print(f"{len(values)} validation eigenvalues from {len(graphs)} graphs; {filters.shape[1]} filters")
    for degree in DEGREES:
        print(f"degree {degree}: {100 * shares[degree]:.4f}% of filter variance unexplained")


if __name__ == "__main__":
    main()
