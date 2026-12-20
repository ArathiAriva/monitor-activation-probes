"""Score saved activations with one of the released probe NPZ files."""

import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", help="Released probe NPZ")
    parser.add_argument("activations", help="NPY with shape (5120,) or (n, 5120)")
    parser.add_argument("--layer", type=int, help="Layer for multi-layer directions")
    args = parser.parse_args()
    features = np.load(args.activations, allow_pickle=False).astype(np.float32)
    if features.ndim not in (1, 2) or features.shape[-1] != 5120:
        parser.error("expected a vector or matrix with 5120 activation features")
    with np.load(args.probe, allow_pickle=False) as weights:
        if "coef" in weights:
            if args.layer is not None:
                parser.error("the Backdoor file already specifies its layer")
            features -= weights["mean"].astype(np.float32)
            features /= weights["scale"].astype(np.float32)
            scores = features.astype(np.float64) @ weights["coef"].astype(np.float64)
            scores += float(weights["intercept"])
        else:
            layer = 32 if args.layer is None else args.layer
            key = f"unit_L{layer}"
            if key not in weights:
                parser.error(f"no unit vector for layer {layer}")
            scores = features.astype(np.float64) @ weights[key].astype(np.float64)
    for score in np.atleast_1d(scores):
        print(float(score))


if __name__ == "__main__":
    main()
