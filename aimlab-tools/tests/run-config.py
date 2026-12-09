"""Run the registered Hot-Ham implementation with a caller-generated JSON config."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def datasets(config):
    splits = ("trainset",) if config.get("testset") is None else ("trainset", "testset")
    for split in splits:
        root = config.get(split)
        if not isinstance(root, str) or not root.strip():
            raise ValueError(f"{split} must be a nonempty directory path")
        if not Path(root).is_dir():
            raise NotADirectoryError(f"{split} is not a directory: {root}")

    import torch
    from hotham.tools.generate_dataset import AbacusData, OpenmxData, Parameters, tensor2device

    reader = {"abacus": AbacusData, "openmx": OpenmxData}[config["dft"]]
    target = {"lcao": "ham", "orthtb": "band"}[config["hamiltonian_type"]]
    if target == "band":
        config.setdefault("magnetism", "nonmag")
        config.setdefault("soc", False)
    config.setdefault("int_dtype", "int64")
    config.setdefault("float_dtype", "float32")
    params = Parameters(config)
    for split in splits:
        samples = reader(params, params[split], target).dataset
        if not samples:
            raise ValueError(f"No structures found for {split} under {params[split]}")
        torch.save(tensor2device(samples, "cpu"), f"{split}.pth")
        del samples  # Release the training data before loading a potentially large test set.


def band(config):
    defaults = {
        "int_dtype": "int64", "float_dtype": "float32", "device": "cuda",
        "band_kpoints_num": 45, "dos_kpoints_use_irreducible_k": True,
        "dos_sigma": 0.05, "dos_energy_range": [-2, 2, 400],
    }
    for key, value in defaults.items():
        config.setdefault(key, value)
    model = config.pop("export", None)
    if model is not None:
        import yaml

        representation = model["hamiltonian_type"]
        filenames = {"lcao": ("h_pred_0.csr", "olp.csr"), "orthtb": ("hrs1_nao.csr", "srs1_nao.csr")}
        if representation == "lcao":
            spinor = model["soc"] or model["magnetism"] == "non-collinear"
            expected_spin = 4 if spinor else (2 if model["magnetism"] == "collinear" else 1)
        else:
            expected_spin = 4 if model["using_soc"] else 1
        if config["spin"] != expected_spin:
            raise ValueError(f"Configured spin must match the model ({expected_spin})")
        config["H_pred_0_csr"], config["S_csr"] = filenames[representation]
        if config["spin"] == 2:
            config["H_pred_1_csr"] = "h_pred_1.csr"
        for key in ("int_dtype", "float_dtype", "device"):
            model.setdefault(key, config[key])
        model.pop("testset", None)
        model.update(prediction=2, write=["h_pred", "olp"])
        for key in ("trainset", "init_from_checkpoint"):
            if not Path(model[key]).is_file():
                raise FileNotFoundError(model[key])
        path = Path("hotham-export.yaml")
        path.write_text(yaml.safe_dump(model), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc_per_node=1", "-m", "hotham.entrypoints.main", str(path)], check=True)

    import torch
    from hotham.tools.diagonal import Electron

    with torch.no_grad():
        Electron(config).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["datasets", "band"])
    parser.add_argument("config", type=Path, help="JSON mapping; data paths resolve from cwd")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    {"datasets": datasets, "band": band}[args.task](config)
