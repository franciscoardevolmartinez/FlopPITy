# FlopPITy Detailed Guide

normalizing **Flo**w exo**p**lanet **P**arameter **I**nference **T**oolk**y**t

FlopPITy is a small Python package for atmospheric retrievals with
simulation-based inference. It wraps an arbitrary spectral simulator and trains
an SNPE-C posterior estimator from `sbi`, using neural spline flows by default.

The typical workflow is:

1. Load one or more observed spectra.
2. Define the parameters and prior bounds.
3. Run simulator batches over multiple SNPE rounds.
4. Inspect or sample the trained posterior.

FlopPITy includes a toy Gaussian-feature simulator for quick tests and a Python
wrapper for [ARCiS](https://github.com/michielmin/ARCiS). ARCiS itself is not
bundled; install and configure it separately.

## Installation

FlopPITy currently supports Python `>=3.10, <3.13`. Python 3.13 is not
supported.

```bash
conda create -n floppity_env python=3.12.9
conda activate floppity_env
pip install floppity
```

For local development from this repository:

```bash
git clone https://github.com/franciscoardevolmartinez/FlopPITy.git
cd FlopPITy
pip install -e .
```

Some built-in helpers use `scipy` and `tqdm`; install them if your environment
does not already provide them.

## Core Concepts

### Observations

Observation files are plain text files read with `numpy.loadtxt`. Each file must
contain at least three columns:

```text
wavelength    observed_value    uncertainty
```

Additional columns are allowed and are kept in the observation array, but the
retrieval loop uses:

- column 0: wavelength grid
- column 1: observed spectrum
- column 2: observational uncertainty

Load one or more observations with:

```python
R.get_obs(["path/to/obs_0.txt", "path/to/obs_1.txt"])
```

By default, observations are stored as `R.obs[0]`, `R.obs[1]`, and so on. You
can also give them explicit names:

```python
R.get_obs(
    ["path/to/prism.txt", "path/to/miri.txt"],
    obs_names=["prism", "miri"],
)
```

Or pass a mapping directly:

```python
R.get_obs({
    "prism": "path/to/prism.txt",
    "miri": "path/to/miri.txt",
})
```

The simulator must return spectra with matching keys. Named observations are
especially useful for observation-specific post-processing parameters like
offsets and scaling factors.

### Observation Type

Create a retrieval with:

```python
R = Retrieval(simulator)
```

`obs_type` can be:

- `"emis"` or `"emission"` for emission spectra. This is the default.
- `"trans"` or `"transmission"` for transmission spectra.

Emission fluxes are preserved by default. When `log_standardize` is selected,
observed and simulated values below `log_flux_floor` are clipped immediately
before taking `log10`; the default floor is `1e-20`.

### Parameters

Each retrieved parameter is sampled, trained, and stored in the natural units
defined by the bounds you provide. If a parameter should be represented in log
space, define the parameter itself in log space, for example `log_h2o`.

```python
R.add_parameter("temperature", 500, 2500)
R.add_parameter("log_h2o", -12, -1)
```

The full signature is:

```python
R.add_parameter(
    parname,
    min_value,
    max_value,
    log_scale=False,
    post_process=False,
    universal=True,
)
```

Current notes:

- `min_value` and `max_value` define the uniform prior bounds in natural units.
- `log_scale` is stored as metadata. If you need log-space sampling today, pass
  log-space bounds yourself.
- `post_process=True` marks a parameter as belonging to a post-processing
  function rather than the simulator.
- `universal` is stored as metadata for multi-model workflows.

## Quick Start With the Toy Simulator

The bundled `mock_simulator` creates spectra from Gaussian absorption features.
It expects parameters grouped as centers, widths, and amplitudes. For one
Gaussian feature, define three parameters.

```python
import numpy as np

from floppity import Retrieval
from floppity.helpers import create_obs_file
from floppity.simulators import mock_simulator

# Build a tiny synthetic observation.
wvl = np.linspace(1.0, 2.0, 100)
flux = 1.0 - 0.1 * np.exp(-0.5 * ((wvl - 1.45) / 0.08) ** 2)
err = np.full_like(wvl, 0.01)
obs = create_obs_file(wvl, flux, err)
np.savetxt("obs_mock.txt", obs)

R = Retrieval(mock_simulator, obs_type="trans")
R.get_obs(["obs_mock.txt"])

R.add_parameter("center", 1.1, 1.9)
R.add_parameter("sigma", 0.03, 0.2)
R.add_parameter("amplitude", 0.01, 0.3)

flow_kwargs = {
    "flow": "nsf",
    "transforms": 5,
    "hidden": 50,
    "blocks": 2,
    "bins": 10,
}

training_kwargs = {
    "max_num_epochs": 50,
}

R.run(
    n_rounds=3,
    n_samples=500,
    flow_kwargs=flow_kwargs,
    training_kwargs=training_kwargs,
    output_dir="output_mock",
)

fig = R.plot_corner(n_samples=2000)
```

## Posterior Training Movie

The movie embedded in the README shows the first 500 epochs of a 635-epoch
round-1 neural posterior estimation run, with one frame per epoch at 24 fps.
Each frame draws 1,000 samples from that epoch's posterior. Blue shading shows
the joint parameter density, the 2D contours mark 1-sigma and 3-sigma regions,
and the one-dimensional marginals use 25 bins with smoothing 0.9. The
upper-right panel compares the observed spectrum and its errors with the median
predicted noiseless spectrum and its central 68.27% and 99.73% predictive
bands. There is no Nautilus overlay; the spectrum legend is fixed at the
bottom right and the plot has no grid.

The demonstration uses:

- a cloud-free synthetic 1–5 micron spectrum at approximately `R=100` and
  `S/N=20`;
- 10 parameters: `Tbottom`, five `dlogT/dlogP` pressure-temperature gradients,
  H₂O, CH₄, radius, and `log g`;
- 32,768 simulations drawn from the prior;
- an NSF with five transforms, hidden width 32, two residual blocks, and eight
  spline bins;
- no learned spectral embedding and frozen 1,000-quantile preprocessing; and
- Adam with learning rate `1e-4`, batch size 200, and patience 20.

Because this is round 1, training uses the ordinary negative log-likelihood,
not an atomic or weighted combined loss. Validation membership is fixed. The
epoch snapshots were generated by a separate seeded replay; the training and
validation losses at every epoch matched the original run within the numerical
comparison tolerances.

## ARCiS Workflow

FlopPITy can parse ARCiS input files for observation paths and fitted
parameters:

```python
from floppity import Retrieval
from floppity.simulators import ARCiS, read_ARCiS_input

arcis_input = "path/to/arcis_input.in"
pars, obs_dict = read_ARCiS_input(arcis_input)

R = Retrieval(ARCiS, obs_type="emis")
R.parameters = pars
R.get_obs(obs_dict)
```

Pass ARCiS runtime options through `simulator_kwargs`:

```python
ARCiS_kwargs = {
    "input_file": arcis_input,
    "output_dir": "output_ARCiS",
    "ARCiS_dir": "/usr/local/bin/ARCiS",
    "num_threads": "4",
    "save_atmosphere": True,
}

R.run(
    n_rounds=5,
    n_samples_init=256,
    n_samples=256,
    n_threads=2,
    simulator_kwargs=ARCiS_kwargs,
    output_dir="output_retrieval",
)
```

ARCiS wrapper notes:

- `input_file` defaults to `"arcis_input.in"`.
- `output_dir` defaults to `"./arcis_outputs"`.
- `ARCiS_dir` defaults to `"/usr/local/bin/ARCiS"`.
- `num_threads` sets `OMP_NUM_THREADS` for the ARCiS subprocess.
- `arcis_file_dir` controls the folder used for ARCiS input copies, logs,
  parameter-grid files, and collected atmosphere files. Relative paths are
  created inside the ARCiS `output_dir`; the default is `arcis_files`.
- `save_atmosphere` defaults to `True`. When enabled, FlopPITy gathers every
  model's `mixingratios.dat` into one file per retrieval round.
- `atmosphere_file` defaults to `"mixingratios.dat"`.
- `atmosphere_output` can override the output filename. By default the wrapper
  writes `mixingratios_round_<round>.dat` in `arcis_file_dir`.
- `log_dir` controls where ARCiS subprocess logs are written. Relative paths
  are created inside `arcis_file_dir`; the default is `logs`.
- `parameter_grid_dir` controls where ARCiS parameter grid files are written.
  Relative paths are created inside `arcis_file_dir`; the default is
  `parameter_grids`.
- At the start of `R.run()`, FlopPITy freezes the ARCiS input by copying it to
  `arcis_file_dir`, forcing or adding `makeai=.true.`, and using that frozen
  copy for every later ARCiS subprocess call in the run. This protects a
  running retrieval from accidental edits to the original input file.
- Temporary `outputARCiS_*` directories are removed after spectra and
  atmosphere structures are read.
- ARCiS logs are collected under the configured log directory.
- Parameter grid files are collected under the configured parameter-grid
  directory.

The combined atmosphere file contains one block per simulated model, prefixed
by a comment with the retrieval round, global model index, thread index, local
model index, and parameter vector. This is designed to preserve atmospheric
structures even though the temporary ARCiS model directories are cleaned up.

See `examples/ARCiS_retrieval.py` for a complete script-style example.

### Binary Or Multi-Component Models

FlopPITy itself does not need special binary-retrieval logic. It samples
whatever parameters you define, converts them to physical values, and passes
the resulting parameter matrix to the simulator. A binary retrieval therefore
works by defining one block of parameters per component and using a simulator
that splits those blocks and combines the spectra.

Use `make_binary_simulator` to wrap any simulator that follows the FlopPITy
simulator contract:

```python
from floppity import Retrieval
from floppity.simulators import ARCiS, make_binary_simulator, read_ARCiS_input

arcis_input = "path/to/arcis_input.in"
base_parameters, obs_dict = read_ARCiS_input(arcis_input)

binary_simulator, binary_parameters = make_binary_simulator(
    ARCiS,
    base_parameters,
    shared_parameters=["log_h2o", "log_ch4"],
    weight_parameters={"column_fraction": (0, 1)},
)

R = Retrieval(binary_simulator, obs_type="emis")
R.parameters = binary_parameters
R.get_obs(obs_dict)

R.run(
    simulator_kwargs=ARCiS_kwargs,
    n_rounds=5,
    n_samples=256,
)
```

In this example, `log_h2o` and `log_ch4` are sampled once and reused for both
components, while all other parameters are duplicated with `_1` and `_2`
suffixes. This lets you keep shared chemistry while allowing parameters such as
temperature, radius, or gravity to differ between components. The
`column_fraction` parameter is also sampled once; for two components it combines
the spectra as `column_fraction * component_1 + (1 - column_fraction) *
component_2`.

The wrapper expects the underlying simulator to accept a single-component
parameter matrix and return spectra keyed like the observations. It calls that
simulator once per component and combines the returned spectra.

Before simulator calls, each sample's components are sorted by the first
component-specific parameter in the single-component parameter dictionary, in
descending order. This removes the label-switching degeneracy where component 1
and component 2 can otherwise be interchanged. Shared parameters are not used
for sorting.

Combination options:

- Direct sum, useful for additive binary fluxes:
  `make_binary_simulator(ARCiS, base_parameters, combine="sum")`.
- Fixed weights, useful when the ratio is known:
  `make_binary_simulator(ARCiS, base_parameters, component_weights=[0.3, 0.7])`.
- Sampled binary fraction, useful for two atmospheric columns:
  `make_binary_simulator(..., weight_parameters={"column_fraction": (0, 1)})`.
- Sampled weights for `N` components:
  `make_multi_component_simulator(..., n_components=N, weight_parameters={...})`.

Weights are normalized by default. For example, sampled weights `[1, 1, 2]`
are applied as `[0.25, 0.25, 0.5]`. Pass `normalize_weights=False` if you want
absolute multiplicative weights.

For more than two components, use `make_multi_component_simulator` and pass
`n_components=N`.

`ARCiS_binary` and `ARCiS_multiple` are still available for older scripts, but
new code should prefer the generic wrappers.

## Running Retrievals

The main entrypoint is:

```python
R.run(
    n_threads=1,
    n_samples=4096,
    n_samples_init=None,
    resume=False,
    n_rounds=5,
    n_aug=1,
    flow_kwargs=None,
    training_kwargs=None,
    simulator_kwargs=None,
    output_dir="output_FlopPITy",
    save_data=False,
    sample_prior_method="sobol",
    reuse_prior=None,
    alpha=0,
    pca_components=None,
    fit_radius=False,
    radius_bounds=None,
    radius_reference=1.0,
    save_posterior_samples=False,
    save_sbi_data=None,
    training_device="auto",
)
```

Important options:

- `n_rounds`: number of SNPE rounds to run in this call.
- `n_samples_init`: samples for the first round. Defaults to `n_samples`.
- `n_samples`: samples for later rounds.
- `n_threads`: number of Python worker processes for simulator calls.
- `training_device`: neural-network training device. The default, `"auto"`,
  uses CUDA when available, then Apple Metal (MPS), and otherwise the CPU.
  Simulator calls still run in CPU worker processes.
- `n_aug`: repeats each simulated spectrum with fresh observational noise.
- `flow_kwargs`: arguments forwarded to `density_builder`.
- `training_kwargs`: arguments forwarded to `sbi` training.
- `simulator_kwargs`: arguments forwarded to your simulator.
- `output_dir`: checkpoint, setup log, and optional data output directory.
- `save_data`: if `True`, writes per-round compressed NumPy archives at
  `rounds/round_<NNN>/training_data.npz`.
- `sample_prior_method`: one of `"sobol"` or `"random"` for the initial round.
- `reuse_prior`: path to previous saved training data to reuse initial prior
  simulations. New outputs use `rounds/round_<NNN>/training_data.npz`; legacy
  `data_<round>.pkl` files are still readable.
- `alpha`: currently ignored. Later rounds sample from the latest posterior
  proposal directly while posterior inflation is parked for debugging.
- `pca_components`: optional number of PCA components to train on the
  preprocessed spectra before they are passed to the neural density estimator.
- `fit_radius`: optional analytic radius fitting for emission spectra. When
  `True`, do not include radius as a sampled parameter; compute each model at
  `radius_reference` and FlopPITy will scale each simulated spectrum by the
  best-fitting `(R / radius_reference) ** 2`.
- `radius_bounds`: optional `(min_radius, max_radius)` bounds for analytic
  radius fitting.
- `radius_reference`: reference radius used by the simulator when
  `fit_radius=True`. The default assumes models are generated at `1.0 Rjup`.
- `save_posterior_samples`: if `True`, draw and save 1000 diagnostic posterior
  samples after each round.
- `save_sbi_data`: if `True`, write the exact normalized arrays passed to SBI.
  Defaults to the value of `save_data`.
- `resume`: continue training from an already trained and loaded retrieval.

### Sampling Methods

The initial round can be sampled with:

- `"sobol"`: low-discrepancy Sobol samples. Sobol points are generated in
  `[0, 1]^D` and immediately scaled to natural parameter units before SBI sees
  them. The sample count is rounded to the nearest power of two because Sobol
  sequences require it.
- `"random"`: samples from the natural-unit uniform prior.

Later rounds always sample from the latest posterior proposal.

### Ensemble Retrievals

Because SNPE training is stochastic, you can repeat the same retrieval several
times and aggregate the file outputs:

```python
summary = R.run_ensemble(
    n_members=5,
    output_dir="output_FlopPITy_ensemble",
    n_rounds=5,
    n_samples=4096,
    simulator_kwargs=simulator_kwargs,
)
```

Each member is written to `member_001`, `member_002`, and so on. The first
member writes `member_001/rounds/round_000/training_data.npz`; later members
automatically pass that file as `reuse_prior`, so the prior simulations are
shared while later posterior rounds remain independently trained. Aggregated
files are written under `aggregated/`, including per-round posterior samples,
concatenated `training_data.npz` archives, and combined ARCiS atmosphere files
when ARCiS outputs are present.

To add more members to an existing ensemble later:

```python
summary = R.run_ensemble(
    n_members=2,
    output_dir="output_FlopPITy_ensemble",
    resume=True,
    add_members=True,
    n_rounds=5,
    n_samples=4096,
    simulator_kwargs=simulator_kwargs,
)
```

With `add_members=True`, `n_members=2` means "append two new members" such as
`member_006` and `member_007`. With `resume=True` and `add_members=False`,
`n_members` is treated as the desired total number of members, so
`n_members=10` extends the ensemble only until it contains ten members.

To add more rounds to every existing member instead:

```python
summary = R.run_ensemble(
    output_dir="output_FlopPITy_ensemble",
    resume=True,
    extend_rounds=True,
    n_rounds=2,
    n_samples=4096,
    simulator_kwargs=simulator_kwargs,
)
```

With `extend_rounds=True`, `n_rounds=2` means "run two additional rounds for
each existing member". This resumes each member from its own
`member_XXX/retrieval.pkl` checkpoint and samples from that member's latest
posterior proposal.

### Analytic Radius Fitting

For single-object emission retrievals, radius can be removed from the sampled
parameter space and fitted analytically for every simulated model:

```python
R = Retrieval(simulator, obs_type="emis")

# Add temperature, gravity, chemistry, clouds, etc., but not radius.
R.add_parameter("Teff", 300, 1200)
R.add_parameter("logg", 3.0, 5.5)

R.run(
    fit_radius=True,
    radius_reference=1.0,
    radius_bounds=(0.7, 1.5),
)
```

The simulator should return fluxes computed at `radius_reference`. FlopPITy
then computes the weighted least-squares flux scale that best matches all
observations for each model and multiplies the spectra by that scale. Since
emission flux scales as `R ** 2`, the fitted radius is
`radius_reference * sqrt(scale)`.

Do not include radius as a sampled retrieval parameter when `fit_radius=True`.
The option fits an additional multiplicative flux scale; if the simulator is
already changing radius internally, the fitted value is only the extra scale
relative to whatever radius the simulator used.

If `save_data=True`, fitted radii are saved in each
`rounds/round_<NNN>/training_data.npz` file as `fitted_radii`. This option is
currently a single global scale for the full model spectrum. For binary or
multi-component retrievals, that is not the same as fitting independent radii
for each component, because many component-radius combinations can produce the
same summed spectrum.

### Flow Options

`flow_kwargs` are passed into `sbi.neural_nets.posterior_nn`. Common options:

```python
flow_kwargs = {
    "flow": "nsf",
    "transforms": 5,
    "hidden": 50,
    "blocks": 2,
    "bins": 10,
    "dropout": 0.0,
    "z_score_theta": "independent",
    "z_score_x": "independent",
    "use_batch_norm": False,
    "bounded_theta": False,
    "bounded_theta_eps": 1e-6,
}
```

NSF uses SBI's unbounded output by default. Set `bounded_theta=True` to map every
natural parameter from its prior interval `[low, high]` to
`logit((theta - low) / (high - low))` before building the estimator. The NSF is
then trained in unconstrained space, while posterior samples and densities
remain exposed in natural units. The density includes the change-of-variables
Jacobian in both the first-round and sequential SNPE-C losses. Values within
`bounded_theta_eps` of a boundary are clipped before taking the logit, so the
transformation is approximate inside those narrow boundary strips.

### Learned Spectral Embeddings

By default, FlopPITy passes spectra directly to the density estimator through
SBI's identity embedding. To learn separate summaries for each observation
and combine them before the posterior estimator, configure the automatic
embedding before starting the retrieval:

```python
R.embedding()
R.run()
```

The default per-observation selection policy is:

```text
fewer than 500 points       -> MLP
500 through 1,500 points    -> MLP when mean R < 1000, otherwise CNN
more than 1,500 points      -> CNN
```

Supply instrumental resolving power to `get_obs` as a scalar or a
wavelength-dependent array for each observation. FlopPITy uses the finite,
positive mean:

```python
R.get_obs(
    {"prism": "prism.txt", "g395h": "g395h.txt"},
    resolving_power={"prism": 100, "g395h": 2700},
)
R.embedding()
```

When resolving power is missing, FlopPITy estimates the mean sampling
resolution from `wavelength / abs(wavelength spacing)` and emits a warning.
This fallback can differ from instrumental resolving power when spectra are
oversampled or rebinned.

The defaults are an MLP with one 64-unit layer and a position-aware CNN with
channels `(16, 32, 64)`, kernels `(9, 7, 5)`, a dilated residual block, and
eight-bin average and maximum pooling. Every observation produces 64 features.
The default `mode="concatenate"` concatenates those outputs directly and then
applies `LayerNorm(64 * N)`, where `N` is the number of observations. There is
no dense fusion layer in this mode: one observation therefore supplies 64
conditioning features to the posterior flow, two supply 128, and so on.
Separate branches prevent convolution across instrument joins or gaps
represented as separate observation files.

The earlier learned fusion architecture is retained as an explicit option:

```python
R.embedding(mode="projected", output=128)
```

Projected mode applies `Linear(64 * N, output)`, `SiLU`, and
`LayerNorm(output)`. Its `output` dimension is configurable. Setup logs and
saved retrievals created before the mode option existed are interpreted as
projected embeddings, preserving their original architecture during loading
and inference.

The optional `depth`, `hidden`, `channels`, `pooling_bins`, `mode`,
`mlp_below`, `cnn_above`, and `resolving_power_cut` arguments adjust the
architectures and selection boundaries; `output` applies only to projected
mode. If `N * hidden` is smaller than twice the number of retrieval parameters,
where `N` is the number of observations, FlopPITy emits a warning before
building the posterior. If PCA is enabled,
FlopPITy uses one MLP over the PCA components because PCA removes wavelength
locality and observation boundaries. SNPE jointly trains the selected branches
and posterior estimator (plus the fusion layer in projected mode), retaining
their weights as simulations accumulate across rounds. Treat the embedding as
a model choice: compare it against the identity baseline on held-out synthetic
observations and across multiple training seeds.

With the default `training_device="auto"`, the embedding and density estimator
are moved together to the selected GPU. Simulations and accumulated training
examples remain in system memory; SBI transfers each training batch to the GPU.
This avoids storing all simulations from every SNPE round in GPU memory. Set
`training_device="cpu"` to disable accelerator training or select an explicit
device such as `training_device="cuda:1"`.

### Training Options

`training_kwargs` are passed directly to `sbi`'s `.train(...)` method. FlopPITy
sets `use_combined_loss=True` unless explicitly overridden and otherwise leaves
SBI's training defaults untouched. For example:

```python
training_kwargs = {
    "max_num_epochs": 100,
    "stop_after_epochs": 20,
    "learning_rate": 1e-3,
    "num_atoms": 20,
    "training_batch_size": 128,
}
```

The accepted keys depend on your installed `sbi` version.

## Saving, Loading, and Resuming

Retrieval objects can be saved manually:

```python
R.save("retrieval.pkl")
```

And loaded with:

```python
from floppity import Retrieval

R = Retrieval.load("retrieval.pkl")
```

`run(...)` also writes checkpoints:

- `retrieval_setup.json`: JSON summary of the run setup, including observation
  sources and shapes, parameter metadata, preprocessing, simulator name,
  `flow_kwargs`, `training_kwargs`, and `simulator_kwargs`.
- `retrieval_pre_round_<N>.pkl`: state after generating data for round `N`, but
  before training that round. FlopPITy keeps only the latest pre-round
  checkpoint and removes older ones.
- `retrieval.pkl`: state after each successfully completed training round.
- `posterior_samples_round_<N>.txt`: optional 1000 natural-unit samples from the
  trained posterior after round `N`, with parameter names in the header. Written
  when `save_posterior_samples=True`.
- `observations/`: copies of the observation files passed to `get_obs`, so the
  retrieval output contains the data needed to reproduce the setup.
- `rounds/round_<NNN>/training_data.npz`: optional per-round training arrays
  written when `save_data=True`. These archives store the sampled natural-unit
  parameters, raw simulator spectra, post-processed spectra, and per-sample
  source labels (`prior` or `proposal`) while preserving observation keys such
  as `obs1` or `miri`.
- `rounds/round_<NNN>/sbi_data.npz`: optional SBI-facing arrays written when
  `save_sbi_data=True` or when `save_data=True` and `save_sbi_data` is left as
  `None`. It contains `theta`, the preprocessed simulator output `x`, and
  `default_x`, the preprocessed observation used for posterior inference.

Pickle is still used for retrieval checkpoints because those contain trained
Python and `sbi` objects. Array-heavy training data is written as `.npz`, which
is smaller, easier to inspect with NumPy, and less coupled to Python object
internals.

The output paths and training-data serialization are centralized in
`floppity.RetrievalOutput`. You usually do not need to instantiate it directly,
but it is useful for inspecting saved round data:

```python
from floppity import RetrievalOutput

data = RetrievalOutput.load_round_data(
    "output_FlopPITy/rounds/round_000/training_data.npz"
)
theta = data["par"]
spectra = data["spec"]
retrieved_spectra = data.get("post_spec", spectra)
sample_sources = data.get("sample_sources")
```

Resume from a completed checkpoint with:

```python
R = Retrieval.load("output_FlopPITy/retrieval.pkl")
R.run(
    resume=True,
    n_rounds=3,
    n_samples=500,
    output_dir="output_FlopPITy",
)
```

When `resume=True`, FlopPITy samples from the last stored posterior proposal.
It does not repeat the initial prior-sampling round.

### Re-running From A Setup Log

You can rebuild a retrieval from a previous `retrieval_setup.json`:

```python
from floppity import Retrieval

R = Retrieval.from_setup("old_output/retrieval_setup.json")
```

This restores the simulator, observations, parameter dictionary,
preprocessing, and saved run options. If the simulator cannot be imported from
the dotted name stored in the JSON, FlopPITy warns and you can pass it
explicitly:

```python
R = Retrieval.from_setup("old_output/retrieval_setup.json", simulator=my_simulator)
```

Run directly from the setup log with optional overrides:

```python
R = Retrieval.run_from_setup(
    "old_output/retrieval_setup.json",
    output_dir="rerun_output",
    n_rounds=3,
    simulator_kwargs={"output_dir": "rerun_arcis_outputs"},
)
```

Overrides are merged into the saved run configuration. Nested dictionaries such
as `flow_kwargs`, `training_kwargs`, and `simulator_kwargs` can override a few
entries without rewriting the whole dictionary. FlopPITy warns about paths from
the setup log that no longer exist so you can edit the JSON or pass overrides.

## Preprocessing

By default, FlopPITy does not preprocess spectra and lets SBI apply its own
configured x z-scoring:

```python
R.preprocessing = []
```

This preserves signed, zero, and negative flux values. Optional preprocessing
remains available when explicitly requested.

You can override `R.preprocessing` with a list of preprocessing function names
before running:

```python
R.preprocessing = ["log", "standardize_1v1"]
```

Available preprocessing functions:

- `softclip`: soft-clips values with `x / (1 + abs(x / 100))`.
- `log`: clips values to `log_flux_floor` (default `1e-20`) and applies
  `log10`.
- `log_standardize`: clips values to `log_flux_floor` (default `1e-20`), applies
  `log10`, fits column-wise mean/std on first-round simulated spectra, and
  reuses that transform for models and observations. Configure the floor when
  constructing the retrieval, for example
  `Retrieval(..., log_flux_floor=1e-30)`.
- `standardize_1v1`: standardizes each spectrum independently and appends that
  row's mean and standard deviation.
- `standardize_global`: column-wise standardization.

Preprocessing is applied to both simulated training spectra and the default
observation used for posterior conditioning. Fitted preprocessing steps are fit
only on simulated training spectra, never on the observed data.

### PCA Compression

Large spectra can be compressed before training by passing `pca_components` to
`run(...)`:

```python
R.preprocessing = ["log"]
R.run(
    n_rounds=5,
    n_samples=512,
    pca_components=50,
)
```

PCA is fit once on the first generated training batch after the normal
preprocessing chain has been applied. The fitted transform is stored on the
retrieval object and reused for every later round, for posterior conditioning,
and when resuming from `retrieval.pkl`. This keeps the feature space fixed
across the whole retrieval.

Notes:

- `pca_components=None` disables PCA.
- If the requested component count is larger than the available rank, FlopPITy
  uses the largest possible count and reports that adjustment.
- Older code that passes `n_pca=...` to `run(...)` is still accepted as an alias
  for `pca_components`.
- Older code that creates `Retrieval(..., do_pca=True)` is still accepted, but
  new code should prefer `pca_components` because it makes the component count
  explicit.

## Post-Processing Parameters

Post-processing parameters are parameters that transform simulator output before
noise is added and before training. Add them with `post_process=True`.

```python
R.add_parameter("RV", -100, 100, post_process=True)
R.add_parameter("vrot", 0, 50, post_process=True)
R.add_parameter("wvl_offset", -0.01, 0.01, post_process=True)
```

Supported function names correspond to functions in `floppity.postprocessing`:

- `RV`: radial velocity Doppler shift in km/s.
- `vrot`: rotational broadening.
- `wvl_offset`: additive wavelength offset.
- `instrumental_broadening`: Gaussian broadening.
- `offset:<obs_key>`: additive flux offset applied only to one observation.
- `scaling:<obs_key>`: multiplicative flux scaling applied only to one
  observation.

Examples for observation-specific parameters:

```python
R.add_parameter("offset:prism", -0.01, 0.01, post_process=True)
R.add_parameter("scaling:miri", 0.8, 1.2, post_process=True)
```

In those examples, `offset:prism` applies to `R.obs["prism"]` and
`scaling:miri` applies to `R.obs["miri"]`.

The underscore form also works, for example `offset_prism`. For older
integer-key workflows, names like `offset1` and `scaling2` still refer to
`R.obs[1]` and `R.obs[2]`.

## Writing a Simulator

A simulator is a callable with this shape:

```python
def simulator(obs, parameters, thread=0, **kwargs):
    ...
    return spectra
```

Inputs:

- `obs`: dictionary of observation arrays, keyed `0`, `1`, ...
- `parameters`: NumPy array of natural parameter values with shape
  `(n_samples, n_simulator_parameters)`.
- `thread`: integer worker index, useful for unique output files in parallel
  runs.
- `**kwargs`: any simulator-specific options passed through `simulator_kwargs`.

Output:

- dictionary with the same keys as `obs`.
- each value must have shape `(n_samples, n_wavelengths_for_that_obs)`.

Minimal example:

```python
def flat_simulator(obs, parameters, thread=0, **kwargs):
    spectra = {}
    level = parameters[:, 0]

    for key, obs_array in obs.items():
        n_wavelengths = len(obs_array[:, 0])
        spectra[key] = np.repeat(level[:, None], n_wavelengths, axis=1)

    return spectra
```

Then:

```python
R = Retrieval(flat_simulator, obs_type="trans")
R.get_obs(["obs.txt"])
R.add_parameter("level", 0.95, 1.05)
R.run(n_rounds=2, n_samples=200)
```

## Inspecting Results

Draw a corner plot from any stored proposal:

```python
fig = R.plot_corner(proposal_id=-1, n_samples=5000)
```

Draw posterior samples directly:

```python
samples = R.proposals[-1].sample((5000,))
samples = samples.detach().numpy()
```

Find a MAP estimate from a proposal:

```python
from floppity.helpers import find_MAP

map_estimate = find_MAP(R.proposals[-1])
```

## Helper Functions

`floppity.helpers` includes:

- `create_obs_file(wvl, spectrum, error, *extras)`: create an observation array.
- `convert_cube(thetas, pars)`: convert unit-cube samples to natural values;
  this is mostly useful for external Sobol-style designs.
- `compute_moments(distribution)`: estimate moments from a PyTorch distribution.
- `find_MAP(proposal)`: call `proposal.map(...)` with FlopPITy's defaults.
- `reduced_chi_squared(obs_dict, sim_dict, n_params=0)`: compute reduced
  chi-squared values.
- `find_best_fit(obs_dict, sim_dict)`: find the lowest chi-squared simulation.

## Project Layout

```text
src/floppity/flappity.py       Retrieval class and training loop
src/floppity/simulators.py     mock simulator and ARCiS wrapper
src/floppity/postprocessing.py spectral post-processing functions
src/floppity/preprocessing.py  preprocessing functions
src/floppity/helpers.py        small utilities
examples/                      notebooks and script examples
tests/                         unit tests
```

## Development Checks

From a local checkout:

```bash
PYTHONPATH=src python -m unittest discover -s tests
python -m py_compile src/floppity/flappity.py src/floppity/helpers.py
```

If imports fail inside `sbi`, check that your `torch`, `pyro`, and `sbi`
versions are compatible with each other and with the supported Python range.

## Publishing

GitHub releases automatically publish FlopPITy to PyPI through the
`Publish to PyPI` workflow. The release tag should be a valid version tag such
as `v0.1.0`; package versions are derived from tags with `setuptools_scm`.

Before the first release, configure PyPI Trusted Publishing for this repository:

- PyPI project: `FlopPITy`
- Owner: `franciscoardevolmartinez`
- Repository: `FlopPITy`
- Workflow: `publish-pypi.yml`
- Environment: `pypi`

## Current Limitations

- Python 3.13 is not supported.
- ARCiS must be installed separately.
- `log_scale` is metadata; pass log-space bounds directly when needed.
- Simulator outputs must already be sampled on the observation wavelength grids.
- Resuming depends on pickled `sbi` objects, so it is safest to resume in a
  compatible Python/package environment.
