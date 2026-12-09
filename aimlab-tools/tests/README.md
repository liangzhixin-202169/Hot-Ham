# Hot-Ham integration tests

Scientific cases: not_run. Paths below are repository-relative. Each case README points to original code/resources, not a second scientific implementation.

## Adapter regression (standard library only)

From the repository root, run `python -B aimlab-tools/tests/test_run_config.py -v`. This exercises the JSON CLI with stand-ins for the scientific readers and serialization. It checks routing, split isolation, defaults and failures, not the validity of real tensors or scientific results.

## Dataset adapter check

In a fresh external work directory, set `REPO` to the absolute repository root. For example, stage the `example_orthtb_no_band` carbon structure under `raw/train/` and an independent compatible structure under `raw/test/`, each as `model.xyz`. Write one `dataset.json`:

```json
{
  "trainset": "raw/train", "testset": "raw/test",
  "dft": "openmx", "hamiltonian_type": "orthtb",
  "orbit": {"C": ["2s", "2p"]}, "L_max": 7, "rc": 6.4
}
```

Run `python "$REPO/aimlab-tools/tests/run-config.py" datasets dataset.json` **once**. Inputs resolve from the working directory, not the config file. Both ABACUS and OpenMX use the same settings for both roots: `lcao` reads Hamiltonian/overlap data and `orthtb` reads bands or structures. No automatic split occurs. Keep the recursively scanned trees disjoint. With just the bundled structure, omit `testset` or set it to `null`; only `trainset.pth` should be produced. A supplied empty tree or invalid directory must fail. Never consume partial outputs from a failed run.

For two roots, require exit 0 and load **both** `trainset.pth` and `testset.pth` separately in the consuming environment. Verify sample counts and structure identities against each source, nonempty positions, finite numerical tensors and the case-specific targets below. Structure-only OrthTB and overlap-only LCAO samples are suitable for export, not labeled training/evaluation.

## Scientific cases

| Function | Case directory under aimlab-tools/tests/ | Original resources |
| --- | --- | --- |
| hotham.datasets | example-lcao-abacus-h-spin1 | hotham-tests/datasets/example_lcao_abacus_h_spin1 |
| hotham.datasets | example-lcao-abacus-s-spin1 | hotham-tests/datasets/example_lcao_abacus_s_spin1 |
| hotham.datasets | example-lcao-openmx-h-spin1 | hotham-tests/datasets/example_lcao_openmx_h_spin1 |
| hotham.datasets | example-lcao-openmx-s-spin1 | hotham-tests/datasets/example_lcao_openmx_s_spin1 |
| hotham.datasets | example-orthtb-abacus-band | hotham-tests/datasets/example_orthtb_abacus_band |
| hotham.datasets | example-orthtb-no-band | hotham-tests/datasets/example_orthtb_no_band |
| hotham.datasets | example-orthtb-openmx-band | hotham-tests/datasets/example_orthtb_openmx_band |
| hotham.train | train-example-lcao-spin1 | hotham-tests/training/example_lcao_spin1 |
| hotham.train | train-example-tb | hotham-tests/training/example_tb |
| hotham.eval, hotham.export, hotham.diagonalize, hotham.band | infer-example-lcao | hotham-tests/inference/example_lcao |

Read ../install.md and ../runtime-composition.md first. Dataset cases run on CPU after the required external calculation; supplied training and inference cases require a selected compatible GPU environment. Run in fresh external work directories, with bounded scheduler allocations selected during configuration. Preserve original examples; inspect their jobfiles but do not reuse host/queue paths verbatim.

The original training and LCAO inference cases use their bundled datasets; they do not require regenerated examples or each other's checkpoints. Training completes 10 epochs, saves readable checkpoints every 5 epochs and reports finite loss/metrics. See `infer-example-lcao/README.md` for separate evaluation, export and diagonalization checks, and `train-example-tb/README.md` for optional OrthTB checks using its own trained checkpoint. Record results per stage: a successful export or diagonalization does not establish a successful evaluation.

Record each case's version, environment/device, commands, exit codes, logs and checks in its external work directory, using passed/failed/blocked/not_run. Absent optional engines may be not_run with reason; broken installed engines are blocked. Retain failures; do not auto-resubmit unknown jobs, replace datasets/models or claim scientific accuracy. The training fixtures run for 10 epochs; external-data calculations retain their required producer stages. No unrelated regression tests are included.
