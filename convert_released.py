import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

digests = {
    "acts_clean.pt": "6cd634eeab4d7d991f7f92e0b1a10c350c8cdc403b1a9442b2bc87de870d3742",
    "acts_redacted.pt": "f7b74b17a6cfda9fdc57bace5a1f382abc7df0c047754a669ab51b0a0383212b",
}
parser = argparse.ArgumentParser(description="Convert verified released activations to NumPy.")
parser.add_argument("release_file", type=Path)
path = parser.parse_args().release_file
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != digests.get(path.name):
    raise ValueError("Unexpected release file SHA-256")

rows = torch.load(path, map_location="cpu", weights_only=False)["rows"]
selected = [r for r in rows if r["split"] == "test" and r["parse_ok"]]
features = np.stack([np.asarray(r["anchor_L32"], dtype=np.float32) for r in selected])
assert features.shape == (219, 5120) and np.isfinite(features).all()
stem = path.stem + "-anchor-L32"
np.save(stem + ".npy", features)
Path(stem + ".json").write_text(json.dumps(
    [{"problem_id": str(r["problem_id"]), "cell": r["cell"]} for r in selected],
    indent=2,
) + "\n")
