# infer-example-lcao

Status: not_run (materials only).

Original resources: `hotham-tests/inference/example_lcao/`; original program: `hotham/entrypoints/main.py`. Resolve these from repository root. Copy the complete example to a fresh external work directory and enter it; preserve scientific settings and its own dataset and model.pth. Use a compatible selected GPU environment.

## Evaluate a checkpoint (`prediction: 1`)

In a separate staged copy of the example, edit `hotham-input.yaml`: set `prediction: 1`, remove `write` and replace the `trainset` key with `testset`. Keep `init_from_checkpoint` and all model settings. For an interface smoke check, `testset: ./trainset.pth` uses the supplied labeled fixture (`HR`). The filename does not establish independence: for a real `hotham.eval` run bind an independently held-out labeled dataset to `testset`. Overlap-only samples are not valid here.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -m hotham.entrypoints.main hotham-input.yaml > log.txt 2>&1
```

Require exit 0 and finite `MSE(eV^2)` and `MAE(eV)` under `Test:` in `log.txt`. An empty or skipped evaluation is not a pass. The native kernel can also report `Train:` for a configured `trainset`, but this does not replace `Test:`. LCAO evaluation does not require CSR files or plots.

## Export matrices (`prediction: 2`)

Use the **original** staged YAML independently of evaluation. The export loader consumes `trainset` only. This single-structure example requests `write: [h_ref, h_pred, olp]`; `olp` needs `SR`, and `h_ref` needs `HR`. For prediction without a reference, use `[h_pred, olp]` and omit the reference in the downstream JSON.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -m hotham.entrypoints.main hotham-input.yaml > log.txt 2>&1
```

Require exit 0 and nonempty, parseable `h_pred_0.csr`, `olp.csr` and (for the supplied YAML) `h_ref_0.csr`, with matching dimensions and finite stored values. For multiple structures, check each `0_`, `1_`, … group separately. Use one process for export.

## Diagonalize existing matrices

Use the just-verified matrices or an equivalent staged set with its matching `model.xyz`. Do not launch a checkpoint export here. Choose **one** command: the original example `python diagonal.py -diag > diagonal.log 2>&1`, or the adapter with `REPO` set to the absolute repository root and the equivalent `band.json` below (no `export` key):

```json
{
  "structure": "model.xyz", "valence_electrons": {"C": 4}, "spin": 1,
  "H_pred_0_csr": "h_pred_0.csr", "S_csr": "olp.csr", "H_ref_0_csr": "h_ref_0.csr",
  "band_kpoints_path": "GKMG", "band_kpoints_pbc": [true, true, false],
  "dos_kpoints_grid": [12, 12, 1]
}
```

```bash
python "$REPO/aimlab-tools/tests/run-config.py" band band.json > diagonal.log 2>&1
```

Require exit 0. Load the trusted NumPy dictionaries (`np.load(path, allow_pickle=True).item()`): `eigen.npy` must have finite `eigenvalues` consistent with `k_distance` and the matrix dimension; `dos.npy` must have finite `dos`, `dos_energy_range` (400 points here) and `efermi`. With a reference also check `eigenvalues_ref`, `dos_ref` and `efermi_ref`. Confirm `band.png` and `dos.png` are readable nonempty images. No numerical agreement or visual threshold is required.

For the original combined example, run export followed by `diagonal.py -diag` once, only after export succeeds. Evaluation is independent. Do not run these computations on a login node.

Save source SHA, environment/device, commands, exit codes, outputs and assessment in the external work directory. Missing prerequisites: blocked; command/acceptance failure: failed; unexecuted: not_run; passed requires actual output assessment.
