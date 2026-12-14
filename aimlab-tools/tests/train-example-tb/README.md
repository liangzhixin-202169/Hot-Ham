# train-example-tb

Status: not_run (materials only).

Original resources: `hotham-tests/training/example_tb/`; original program: `hotham/entrypoints/main.py`. Resolve these from repository root. Copy the complete example to a fresh external work directory and enter it; preserve scientific settings and its own dataset. In the staged YAML set `model_save_path: ./model` to exercise the delivery output path. Use a compatible selected GPU environment.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 -m hotham.entrypoints.main hotham-input.yaml > log.txt 2>&1
```

Run subsequent stages only after previous success. A resource manager may select GPU count and rendezvous settings, preserving the original model/scientific inputs. Do not run these computations on a login node.

Acceptance: commands exit 0. Complete 10 epochs with finite loss and reported metrics; write nonempty model/checkpoint/cp5.pth and model/checkpoint/cp10.pth and confirm both checkpoints can be loaded in the selected Hot-Ham environment. No fit-accuracy threshold is required.

Use each example’s own dataset and configuration (epoch: 10, checkpoint_interval: 5). This checks execution and checkpoint output; it does not certify convergence or scientific accuracy.

## Optional OrthTB evaluation and export checks

After training passes, make two independent copies of the staged YAML. In both set `init_from_checkpoint: ./model/checkpoint/cp10.pth` and keep the original GaAs data, model and loss settings (including `delta` and `lr`). Do not use the LCAO inference checkpoint. Run the command above with one process, substituting the respective YAML and a separate log for each check:

- `eval.yaml`: set `prediction: 1` and `dump_sparseH: ./eval`; use `MPLBACKEND=Agg` on headless nodes. Replace `trainset` with `testset` pointing to independent compatible labeled data (`Eig_ref`, `kpoints`, `exp_kr`). If only the bundled training data are available, use them solely for a smoke check, not a held-out score. Require exit 0 and finite `MSE-EIG`, `MAE-EIG` and `MAE-average` under `Test:`. Check readable `figure*.pdf`, finite `eigs*.npy`, `scatter_distx.txt`, `scatter_disty.txt` and readable `hist.pdf` in `eval/test/`.
- `export.yaml`: set `prediction: 2` and `write: [h_pred, olp]`. Only `trainset` is used; matching structure-only data are also valid. Require exit 0, parseable finite `hrs1_nao.csr` and `srs1_nao.csr` with matching dimensions and onsite identity overlap. Multiple structures use `0_`, `1_`, … prefixes. OrthTB does not export `h_ref`. For diagonalization use one matched pair, the corresponding structure and its own valence/k-point settings, not the carbon example's settings.

Save source SHA, environment/device, commands, exit codes, outputs and assessment in the external work directory. Missing prerequisites: blocked; command/acceptance failure: failed; unexecuted: not_run; passed requires actual output assessment.
