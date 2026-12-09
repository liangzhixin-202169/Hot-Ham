"""Exercise the config CLI without a Hot-Ham or PyTorch installation."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch


CLI = Path(__file__).resolve().with_name("run-config.py")


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((CLI.parents[1] / "manifest.json").read_text(encoding="utf-8"))
        cls.nodes = {item["id"]: item for item in manifest["functions"]}

    def test_ports_and_matrix_only_diagonalization(self):
        def ports(name, side):
            return {p["id"]: p for p in self.nodes["hotham." + name][side]}

        datasets = ports("datasets", "outputs")
        for name in ("trainset", "testset"):
            self.assertEqual(datasets[name]["required"], name == "trainset")
            self.assertEqual(datasets[name]["format"], ports("train", "inputs")[name]["format"])
        for task in ("eval", "export"):
            self.assertEqual(ports("train", "outputs")["checkpoint"]["format"],
                             ports(task, "inputs")["model"]["format"])
        matrices = ports("diagonalize", "inputs")
        self.assertEqual({key for key, port in matrices.items() if port["required"]},
                         {"structure", "h-pred-0-csr", "s-csr"})
        self.assertTrue(ports("export", "outputs").keys() <= matrices.keys())
        self.assertNotIn("model", matrices)

    def test_model_specific_training_panel_and_inheritance(self):
        params = self.nodes["hotham.train"]["parameters"]
        keys = {p["id"] for p in params}
        self.assertEqual(len(params), len(keys))
        for model, widths in (("lcao", {"first-channel", "mid-channel"}), ("orthtb", {"ce", "co"})):
            visible = {p["id"] for p in params if p.get("hamiltonian_type", model) == model
                       and not p["display"]["advanced"]}
            self.assertEqual(visible, widths | {"epoch", "lr", "checkpoint-interval", "l-max", "rc"})
            for task in ("eval", "export"):
                inherited = set(self.nodes["hotham." + task]["inherit_train_parameters"])
                self.assertTrue(widths | {"orbit", "rc", "l-max"} <= inherited <= keys)


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(work.name)
        for directory in ("configs", "train", "held out", "empty"):
            Path(directory).mkdir()
        self.config = {"dft": "abacus", "hamiltonian_type": "lcao", "trainset": "train",
                       "magnetism": "nonmag", "soc": False}

    def invoke(self):
        def reader(params, root, target):
            return SimpleNamespace(dataset=[] if root == "empty" else [root])

        self.generator = SimpleNamespace(
            AbacusData=Mock(side_effect=reader), OpenmxData=Mock(side_effect=reader),
            Parameters=Mock(side_effect=dict), tensor2device=lambda data, device: (data, device),
        )
        self.save = Mock()

        path = Path("configs/dataset.json")
        path.write_text(json.dumps(self.config), encoding="utf-8")
        modules = {"hotham.tools.generate_dataset": self.generator,
                   "torch": SimpleNamespace(save=self.save)}
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", [str(CLI), "datasets", str(path)]):
            runpy.run_path(str(CLI), run_name="__main__")

    def test_both_splits_share_parameters_but_not_samples(self):
        self.config.update(testset="held out", float_dtype="float64")
        for dft in ("abacus", "openmx"):
            for model, target in (("lcao", "ham"), ("orthtb", "band")):
                with self.subTest(dft=dft, model=model):
                    self.config.update(dft=dft, hamiltonian_type=model)
                    self.invoke()
                    self.generator.Parameters.assert_called_once()
                    reader, other = self.generator.AbacusData, self.generator.OpenmxData
                    if dft == "openmx":
                        reader, other = other, reader
                    other.assert_not_called()
                    params = reader.call_args_list[0].args[0]
                    self.assertIs(reader.call_args_list[1].args[0], params)
                    self.assertEqual(params["float_dtype"], "float64")
                    self.assertEqual(reader.call_args_list, [
                        call(params, "train", target), call(params, "held out", target),
                    ])
                    self.assertEqual(self.save.call_args_list, [
                        call((["train"], "cpu"), "trainset.pth"),
                        call((["held out"], "cpu"), "testset.pth"),
                    ])

    def test_train_only_and_orthtb_defaults(self):
        self.config = {"dft": "openmx", "hamiltonian_type": "orthtb", "trainset": "train"}
        for optional in ({}, {"testset": None}):
            with self.subTest(optional=optional):
                self.config.update(optional)
                self.invoke()
                params = self.generator.OpenmxData.call_args.args[0]
                self.assertEqual(params, dict(self.config, magnetism="nonmag", soc=False,
                                              int_dtype="int64", float_dtype="float32"))
                self.save.assert_called_once_with((["train"], "cpu"), "trainset.pth")

    def test_trainset_required_even_with_testset(self):
        self.config.pop("trainset")
        self.config["testset"] = "held out"
        with self.assertRaisesRegex(ValueError, "trainset"):
            self.invoke()
        self.save.assert_not_called()

    def test_check_all_paths_before_saving(self):
        for split in ("trainset", "testset"):
            for bad in ("  ", False, "missing", "configs/dataset.json"):
                with self.subTest(split=split, bad=bad):
                    self.config.update(trainset="train", testset="held out")
                    self.config[split] = bad
                    with self.assertRaisesRegex((ValueError, NotADirectoryError), split):
                        self.invoke()
                    self.save.assert_not_called()

    def test_empty_split_is_not_silently_saved_or_skipped(self):
        for split in ("trainset", "testset"):
            with self.subTest(split=split):
                self.config.update(trainset="train", testset="held out")
                self.config[split] = "empty"
                with self.assertRaisesRegex(ValueError, f"No structures.*{split}.*empty"):
                    self.invoke()
                self.assertNotIn(f"{split}.pth", [item.args[1] for item in self.save.call_args_list])


if __name__ == "__main__":
    unittest.main()
