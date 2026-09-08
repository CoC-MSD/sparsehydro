# SparseHydro: One-Stop Hydrologic Modeling and Optimization Implementation Plan

**Research date:** 2026-09-03  
**Target project:** SparseHydro 0.1.0a1  
**Scope:** Hydrology only. Hydraulic solvers, pipe hydraulics, 1D/2D open-channel hydraulics, floodplain hydraulics, kinematic-wave hydraulic routing, Muskingum-Cunge, normal-depth routing, and 2D diffusion-wave methods are intentionally excluded.

---

## Executive decision

SparseHydro already has the right outer abstraction for a one-stop calibration framework: every complete model is an `IModel`, a `CalibrationProblem` discovers calibratable parameters, and any `ISolver` consumes that same problem. The next step should **not** be to turn the current RDII composition into the universal hydrologic architecture, and it should **not** be to recreate HEC-HMS as a monolithic Python clone.

The recommended architecture is:

1. Keep `IModel` as the universal boundary for a complete rainfall-runoff or hydrologic model.
2. Add smaller process protocols for reusable hydrologic components such as canopy, surface storage, loss/infiltration, transform, baseflow, snow, PET/ET, and hydrologic routing.
3. Add a registry/factory so users can instantiate models by a stable name, for example `Model("scs-cn-clark")`, `Model("swmm")`, or `Model("hbv96")`.
4. Use mature external implementations when they are scientifically credible and packageable: PySWMM/swmm-toolkit, pyet, hydrobricks, pywatershed, Raven/RavenPy, HydPy, SuperflexPy, and NOAA-OWP process modules are the strongest current candidates.
5. Implement only the compact HEC-HMS-compatible kernels for which there is no mature exact implementation available. Keep those kernels small, independently tested, and benchmarked against HEC-HMS.
6. Make performance a first-class API concern: compile/static-prepare once, run on contiguous arrays, batch candidate evaluations, cache kernels, parallelize at the right level, and move proven hot loops to Rust/PyO3 only after profiling.
7. Add **SCE-UA** as a first-class solver. SparseHydro does not currently document an SCE-UA solver.
8. Add **Depth-Area-Duration (DAD)** and related Depth-Area-Reduction (DAR) functionality as meteorologic preprocessing utilities, not as `IModel` subclasses.
9. Keep `pip install sparsehydro` useful and self-contained. Use optional extras for external backends and heavy ecosystems, e.g. `pip install "sparsehydro[swmm]"`. Official SparseHydro wheels should eventually contain the accelerated first-party kernels, so users do not need Rust/C compilers for normal installation.

The key product goal is that the user chooses a **hydrologic model or method stack**, not an optimizer-specific API and not necessarily an external engine:

```python
from sparsehydro import Model, Optimizer

model = Model("scs-cn-clark")

opt = Optimizer(
    model=model,
    data=events,
    parameters={
        "loss.cn": (55.0, 95.0),
        "transform.tc_hr": (0.2, 8.0),
        "transform.storage_hr": (0.05, 20.0),
    },
    objective="kge",
)

result = opt.fit(solver="sce-ua", seed=42)
```

The same calibration shell should also work for:

```python
Model("swmm", input_file="project.inp", scope="hydrology")
Model("hbv96", backend="hydrobricks")
Model("gr4j", backend="hydrobricks")
Model("prms", backend="pywatershed")
Model("hec-hms", project="Basin.hms", run="Calibrated", executable="...")
```

The external engine or library is an implementation detail behind `IModel`.

---

## 1. What SparseHydro already gets right

The current SparseHydro documentation states that every model subclasses `IModel`, exposes registered parameters, and is driven through a common lifecycle. `CalibrationProblem` discovers calibratable scalar parameters and bounds, calls the model for each candidate, evaluates one or more objectives, and passes unchanged to any `ISolver` implementation. Current documented solvers are NSGA-II through pymoo, particle swarm through Platypus, SciPy differential evolution/L-BFGS-B, and generic Platypus algorithms. Current optional extras include `rdii`, `platypus`, `torch`, `docs`, and `all`.

That means the fundamental abstraction is already correct:

```text
Hydrologic model implementation
          |
          v
       IModel
  parameters + state
  prepare() + predict()
          |
          v
 CalibrationProblem
          |
     objective(s)
          |
          v
       ISolver
          |
          v
 CalibrationResult
```

The current RDII diagram is only the internal structure of one concrete model. It should not dictate the structure of all future hydrologic models.

**Primary source:** [SparseHydro documentation](https://coc-msd.github.io/SparseHydro/)

### Current gaps relative to a one-stop hydrology package

- No model-name registry/factory.
- No standard plugin entry-point group for third-party hydrologic models.
- No first-class SCE-UA solver.
- No batch model-evaluation API for population optimizers.
- No formal component protocols beyond the current unit-hydrograph interface.
- No canonical forcing/output schema across model families.
- No explicit event-set/continuous-calibration abstraction.
- No DAD/DAR meteorology utilities.
- No first-party performance-kernel layer.
- No standardized external-backend metadata, compatibility reporting, or missing-extra messages.

---

## 2. Product boundary: hydrology only

The package should cover processes that turn meteorologic forcing into runoff, inflow, baseflow, snowmelt, storage change, or routed hydrologic hydrographs. It should not become a hydraulic solver.

### In scope

- Rainfall and meteorologic preprocessing.
- Historical and design-storm construction.
- DAD and DAR analysis.
- Canopy interception.
- Surface/depression storage.
- Infiltration and loss models.
- Direct-runoff transforms and unit hydrographs.
- Conceptual rainfall-runoff models.
- Baseflow models.
- Snow accumulation and melt.
- Potential evapotranspiration / evapotranspiration forcing.
- Continuous water-balance models.
- RDII generation and wastewater inflow/infiltration hydrology.
- Urban subcatchment runoff generation.
- Hydrologic reach/storage routing where flow is routed by empirical or storage equations rather than a hydraulic flow solver.
- Reservoir level-pool / storage-discharge routing based on prescribed curves.
- Single- and multi-event calibration and uncertainty/optimization.

### Explicitly out of scope

- Pipe network hydraulics.
- Dynamic-wave sewer hydraulics.
- 1D/2D shallow-water solvers.
- Floodplain hydraulics.
- Kinematic-wave hydraulic routing.
- Muskingum-Cunge.
- Normal-depth channel routing.
- HEC-HMS 2D Diffusion Wave transform.
- Hydraulic outlet-structure calculations as a first-party model family.

SWMM is still useful, but only as a **hydrologic backend**: expose subcatchment runoff, infiltration, LID hydrologic storage, groundwater inflow, snow, and RDII-related hydrology. Do not expose pipe/link/node hydraulic calibration parameters through the SparseHydro hydrology API.

---

## 3. Target architecture

### 3.1 Keep `IModel` as the complete-model contract

A complete model should continue to implement the lifecycle already present in SparseHydro:

```python
class IModel:
    model_name: str

    def initialize(self) -> None: ...
    def validate(self) -> bool: ...
    def prepare(self, data) -> None: ...
    def predict(self): ...
    def finalize(self) -> None: ...
```

A model may be internally simple or complex. The optimizer must not care.

Examples:

- `RDIIModel`: IA/loss + one or more RTK/UH components.
- `CompositeModel`: canopy + surface + loss + transform + baseflow.
- `SWMMHydrologyModel`: adapter around a SWMM input file and compiled SWMM engine.
- `HydrobricksModel`: adapter around HBV-96, GR4J, GR6J, etc.
- `HECHMSModel`: adapter around a separately installed HEC-HMS application.

### 3.2 Add process-level protocols, but do not make every component a full `IModel`

The current RDII design makes unit-hydrograph components inherit from `IModel`. That works, but a generalized hydrology framework will be cleaner if small process kernels have smaller contracts.

Recommended protocols:

```python
class ICanopy(Protocol):
    def prepare(self, forcing, dt): ...
    def step(self, precip, pet, state, params): ...

class ISurfaceStorage(Protocol): ...
class ILossModel(Protocol): ...
class IRunoffTransform(Protocol): ...
class IBaseflowModel(Protocol): ...
class ISnowModel(Protocol): ...
class IPETModel(Protocol): ...
class IHydrologicRouting(Protocol): ...
```

Then:

```python
model = CompositeModel(
    canopy="simple-canopy",
    surface="simple-surface",
    loss="scs-cn",
    transform="clark",
    baseflow="linear-reservoir",
)
```

`CompositeModel` is the one `IModel`. Components are lightweight kernels.

### 3.3 Canonical parameter names

Use hierarchical names to avoid collisions and make model-agnostic configuration possible:

```text
canopy.max_storage_mm
surface.max_storage_mm
loss.cn
loss.initial_abstraction_ratio
loss.ksat_mm_hr
transform.tc_hr
transform.storage_hr
baseflow.k
snow.melt_factor_mm_c_day
```

External backends can expose namespaced parameters:

```text
swmm.subcatchment.S1.width_m
swmm.subcatchment.S1.percent_impervious
swmm.subcatchment.S1.green_ampt.ksat_mm_hr
```

The registry should also define units, description, default value, hard physical bounds, suggested calibration bounds, whether the parameter is continuous/integer/categorical, and whether changing it invalidates cached model structures.

### 3.4 Canonical forcing schema

Models should declare required forcing fields, not assume one universal DataFrame layout:

```text
precip_mm
pet_mm
air_temp_c
shortwave_w_m2
longwave_w_m2
wind_m_s
relative_humidity_pct
pressure_pa
```

`prepare()` should convert user-facing pandas/xarray inputs once into contiguous numerical arrays used by the hot path.

### 3.5 Registry and factory

Use a registry with lazy import strings:

```python
_BUILTINS = {
    "rdii": "sparsehydro.models.rdii:RDIIModel",
    "scs-cn-clark": "sparsehydro.models.composites:SCSCNClarkModel",
    "green-ampt-clark": "sparsehydro.models.composites:GreenAmptClarkModel",
    "swmm": "sparsehydro.backends.swmm:SWMMHydrologyModel",
    "hbv96": "sparsehydro.backends.hydrobricks:HBV96Model",
}
```

Public API:

```python
model = Model("scs-cn-clark")
model = Model("swmm", input_file="model.inp")
```

Recommended metadata:

```python
Model.info("swmm")
# {
#   "canonical_id": "swmm:hydrology@1",
#   "kind": "engine-adapter",
#   "extra": "swmm",
#   "installed": True,
#   "backend_version": "...",
#   "scope": "hydrology",
# }
```

### 3.6 Stable aliases plus versioned canonical IDs

Human-friendly name:

```text
scs-cn-clark
```

Recorded canonical ID:

```text
native:scs-cn-clark@1
```

This allows future equation or parameterization changes without silently changing calibration reproducibility.

---

## 4. Packaging: optional backends without a fragile core

Python packaging already provides the exact mechanism SparseHydro is using: `[project.optional-dependencies]` in `pyproject.toml`. PyPA explicitly supports extras such as `pip install package[feature]`, environment markers, and self-referencing meta-extras. It also standardizes plugin discovery with package entry points.

**Primary sources:**

- [PyPA: Writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- [PyPA: pyproject.toml specification](https://packaging.python.org/en/latest/specifications/pyproject-toml/)
- [PyPA: Creating and discovering plugins](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/)

### 4.1 Recommended extras

The exact version pins should be selected after an automated compatibility matrix is built; the ranges below are an architectural example, not a final lock file.

```toml
[project.optional-dependencies]

# Existing families
rdii = [
  "scipy",
  "pymoo",
]
platypus = [
  "platypus-opt",
]
torch = [
  "torch",
]

# New hydrology backends/utilities
swmm = [
  "pyswmm>=2.1,<3",
]
pet = [
  "pyet",
]
sce = [
  "sceua>=0.1,<0.2",
]
spotpy = [
  "spotpy>=1.6.7,<2",
]
hydrobricks = [
  "hydrobricks>=0.9,<1",
]
prms = [
  "pywatershed",
]
superflex = [
  "superflexpy>=1.3,<2",
]
hydpy = [
  "HydPy>=6.4,<7",
]
raven = [
  "ravenpy",
]
jhechms = [
  "jhechms>=0.2.3,<0.3",
]
grid = [
  "xarray",
  "dask[array]",
]

# HEC-HMS adapter helpers only; HEC-HMS itself remains external.
hms = [
  "platformdirs",
]

# Curated set that is expected to install cleanly on supported platforms.
# Do not automatically include externally installed software or packages with
# narrow interpreter/platform support until CI proves compatibility.
all-hydro = [
  "sparsehydro[rdii,platypus,swmm,pet,sce,grid]",
]
```

### 4.2 What an extra can and cannot do

`pip install "sparsehydro[swmm]"` can install:

- Python packages.
- Compiled extensions when PyPI has matching wheels.
- Libraries that bundle native code inside wheels.

It cannot reliably install:

- A separately licensed desktop application that requires its own acceptance/workflow.
- Arbitrary system packages on every operating system.
- An external executable for which no redistributable wheel is published.

### 4.3 SWMM is a good extra because the engine is wheel-distributable

EPA SWMM is open source and publicly available. `swmm-toolkit` provides Python wrappers around the SWMM solver/output libraries and currently publishes production/stable compiled wheels for major platforms. PySWMM depends on this ecosystem and can select specific SWMM engine versions through its own extras.

Recommended user experience:

```bash
pip install "sparsehydro[swmm]"
```

Then:

```python
model = Model("swmm", input_file="watershed.inp", scope="hydrology")
```

**Sources:**

- [EPA SWMM](https://www.epa.gov/water-research/storm-water-management-model-swmm)
- [swmm-toolkit on PyPI](https://pypi.org/project/swmm-toolkit/)
- [PySWMM on PyPI](https://pypi.org/project/pyswmm/)

### 4.4 HEC-HMS should not be bundled into SparseHydro

HEC-HMS exposes public Java/Jython APIs and can run headlessly with `-script`. That makes it feasible to create an adapter. However, HEC software has its own terms of use, including restrictions on modification/decompilation and conditions on redistribution. HEC-HMS is also a separately distributed application measured in hundreds of MB.

Recommended behavior:

```bash
pip install "sparsehydro[hms]"
```

installs only the SparseHydro-side adapter/helper dependencies. The user separately installs HEC-HMS and accepts HEC's terms.

```python
model = Model(
    "hec-hms",
    project="project.hms",
    run="Calibrated",
    executable=r"C:\Programs\HEC-HMS-4.13\hec-hms.cmd",
)
```

The adapter should use HEC's supported public scripting/API path. Do not reverse engineer HMS internals.

**Sources:**

- [HEC-HMS Jython/headless scripting](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsguides/basic-model-setup/hec-hms-project-management-improvements/running-hec-hms-with-jython)
- [HEC software terms](https://www.hec.usace.army.mil/SOFTWARE/terms_and_conditions.aspx)
- [HEC-HMS downloads](https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx)

### 4.5 Never import optional backends eagerly

Bad:

```python
# sparsehydro/__init__.py
from sparsehydro.backends.swmm import SWMMHydrologyModel
```

if that module imports PySWMM immediately.

Recommended lazy loading:

```python
from importlib import import_module


def load_target(target: str):
    module_name, object_name = target.split(":", 1)
    module = import_module(module_name)
    return getattr(module, object_name)
```

Backend module:

```python
try:
    import pyswmm
except ImportError as exc:
    raise ImportError(
        'SWMM support is not installed. '
        'Install it with: pip install "sparsehydro[swmm]"'
    ) from exc
```

### 4.6 Third-party plugins

A third party should be able to publish `sparsehydro-my-model` without modifying SparseHydro itself:

```toml
[project.entry-points."sparsehydro.models"]
my-model = "sparsehydro_my_model:MyModel"
```

SparseHydro discovers installed plugins with:

```python
from importlib.metadata import entry_points

plugins = entry_points(group="sparsehydro.models")
```

Recommended entry-point groups:

```text
sparsehydro.models
sparsehydro.loss_models
sparsehydro.transforms
sparsehydro.baseflow_models
sparsehydro.snow_models
sparsehydro.pet_models
sparsehydro.hydrologic_routing
sparsehydro.solvers
```

### 4.7 Do not make `all-hydro` equal literally everything

A meta-extra should be curated to install reliably. Do not put HEC-HMS itself into it. Be cautious about packages that currently have narrow Python-version or platform wheel support. Keep explicit extras for those backends and expand `all-hydro` only when CI proves that the combination is supportable.

---

## 5. Performance architecture

A one-stop optimizer can be unusably slow even when each individual hydrologic equation is simple. The performance design has to exist at the framework level, not just inside individual formulas.

### 5.1 `prepare()` is a compilation stage

Do all static work once:

- Parse input files once.
- Validate and align timestamps once.
- Convert units once.
- Build masks and spatial indices once.
- Precompute cell areas once.
- Convert pandas/xarray to contiguous NumPy arrays once.
- Precompute any parameter-independent unit-hydrograph structures.
- Precompute observed-event masks and objective weights.

Do not rebuild DataFrames, xarray objects, SWMM projects, HEC-HMS projects, or model topology for every optimizer candidate.

### 5.2 Add batch evaluation to the model/problem API

Population methods such as SCE-UA, NSGA-II, PSO, and differential evolution naturally create many candidate parameter vectors at once.

Recommended optional model hook:

```python
class IModel:
    def predict_batch(self, theta: np.ndarray):
        """theta shape = (n_candidates, n_parameters)."""
```

Recommended problem hook:

```python
CalibrationProblem.evaluate_batch(X)
```

Fallback behavior can loop over `evaluate(x)`, but optimized native/JAX/Rust backends can vectorize or parallelize internally.

### 5.3 Flatten parameters before optimization

The named parameter registry is excellent for configuration and reporting, but hot-loop execution should use a positional parameter vector and a precomputed mapping:

```text
[loss.cn, transform.tc_hr, transform.storage_hr, baseflow.k]
```

Avoid repeated dictionary/string lookups at every timestep.

### 5.4 Cache by dependency

Examples:

- Clark time-area histogram depends on geometry/time-distribution options, not necessarily on every candidate parameter.
- SCS UH ordinates depend on lag/time-to-peak and timestep.
- DAD cell areas depend on the grid, not the duration.
- Gridded masks do not change between candidates.

Declare parameter-to-cache dependencies so only the necessary structures are invalidated.

### 5.5 Parallelism strategy

Provide one execution abstraction:

```text
serial
threads
processes
external-engine-workers
(optional later) dask/ray
```

Rules:

- Use threads only when the backend releases the GIL or spends most time in compiled code.
- Use processes for Python-heavy state loops and isolated external engines.
- Avoid nested parallelism, e.g. eight SCE workers each launching eight backend threads.
- Let the optimizer ask the execution layer for candidate evaluation; do not let every solver invent its own multiprocessing implementation.

### 5.6 First-party compiled kernels

For performance-critical first-party models, the preferred long-term path is a Rust extension via PyO3/maturin. Maturin supports mixed Rust/Python packages and stable-ABI (`abi3`) wheels so one compiled wheel can support multiple CPython versions on a given platform.

Recommended strategy:

1. Keep a clear NumPy reference implementation for correctness and debugging.
2. Profile realistic 10,000 to 1,000,000 evaluation workloads.
3. Port only proven hot loops to Rust.
4. Expose coarse-grained functions to Python; do not cross the Python/Rust boundary every timestep.
5. Release official Windows, Linux, and macOS wheels in CI.
6. Keep cross-backend golden tests so NumPy and Rust produce the same results to documented tolerances.

**Sources:**

- [Maturin bindings and abi3](https://www.maturin.rs/bindings.html)
- [Maturin tutorial](https://www.maturin.rs/tutorial)

High-value Rust targets are stateful loops that do not vectorize cleanly:

- HEC-style Soil Moisture Accounting.
- Layered Green-Ampt and Smith-Parlange event stepping.
- Snowpack state updates.
- Reservoir cascades / linear-reservoir networks.
- DAD inner loops if gridded workloads are large.
- Potentially SCE-UA bookkeeping only if solver overhead is measurable.

Do **not** port trivial one-line transforms just to claim a Rust backend.

### 5.7 JAX is optional, not the universal runtime

JAX can be excellent for large ensembles, JIT compilation, GPU execution, and differentiable hydrology. `jHECHMS` demonstrates a workable dual NumPy/JAX pattern. However, forcing JAX into the base installation would make SparseHydro heavier and more constrained than necessary. Keep it optional, analogous to the existing `torch` extra.

---

## 6. HEC-HMS hydrology method coverage: what should be reused versus implemented

### 6.1 Important finding: there is no mature drop-in Python HEC-HMS replacement

The package survey did **not** identify a mature Python library that implements the full current HEC-HMS hydrologic process catalog with documented equation-level parity. The closest current package found is `jHECHMS`, but it currently advertises only four core HEC-HMS algorithms: ATI snow, continuous SCS-CN loss, Clark unit hydrograph, and linear-reservoir baseflow. It is attractive technically because it has NumPy and JAX backends, but it is a new package and is not remotely complete enough to serve as the universal HMS replacement.

That leads to a more practical strategy:

- Reuse broad, mature implementations where the method is genuinely equivalent and independently useful.
- Reuse original/reference model source where HEC-HMS itself is based on that model, such as UEB for the Energy Budget snow family, while validating HEC-specific differences.
- Use HEC-HMS itself as a **golden-reference adapter**, not as the computational core.
- Implement the small missing exact-HMS kernels directly in SparseHydro when no high-quality reusable implementation exists.
- Treat method names such as Green-Ampt or SCS Curve Number as algorithm families: another engine's implementation is not automatically HEC-HMS-equivalent because discretization, initial conditions, impervious-area handling, timestep semantics, and continuous-event bookkeeping can differ.

**Sources:**

- [jHECHMS on PyPI](https://pypi.org/project/jhechms/)
- [jHECHMS source](https://github.com/symfluence-org/jHECHMS)
- [HEC-HMS Technical Reference Manual](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm)

### 6.2 Canopy interception

HEC-HMS currently documents:

- Simple Canopy.
- Dynamic Canopy.
- Gridded application of the simple method is also supported in the program.

**Recommended implementation plan**

| Method | Reuse candidate | Exactness | Recommendation |
|---|---|---:|---|
| Simple Canopy | No compelling external dependency needed | Straightforward to reproduce | Implement natively as a small reference kernel; accelerate only if profiling warrants it |
| Gridded Simple Canopy | Same kernel over cells | Exact if parameter/grid semantics match | Reuse native simple kernel in vectorized/batched form |
| Dynamic Canopy | HEC-specific implementation details | No strong standalone dependency identified | Implement later only if demand exists; validate against HEC-HMS |

**Source:** [HEC-HMS Available Canopy Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/canopy-surface-infiltration-and-runoff-volume/canopy-interception/available-canopy-methods)

### 6.3 Surface/depression storage

Current HEC-HMS capabilities include Simple Surface, Gridded Simple Surface, Dynamic Surface, and Gridded Dynamic Surface. The dynamic method can include Pak & Lee, specified time-series, or no infiltration-limit adjustment.

| Method | Reuse candidate | Exactness | Recommendation |
|---|---|---:|---|
| Simple Surface | No dependency needed | Small storage accounting kernel | Native MVP |
| Gridded Simple Surface | Native simple kernel | Exact if grid semantics match | Native/vectorized |
| Dynamic Surface | No mature standalone equivalent identified | HEC-specific | Tier 2/3 exact implementation only if needed |
| Gridded Dynamic Surface | Same | HEC-specific | Later; prioritize after lumped parity |

**Source:** [HEC-HMS Surface Method documentation](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/4.14/subbasin-elements/selecting-a-surface-method)

### 6.4 Loss and infiltration methods

Current HEC-HMS Technical Reference documentation lists:

- Initial and Constant.
- Deficit and Constant.
- Green and Ampt.
- Layered Green and Ampt.
- Linear Deficit and Constant.
- SCS Curve Number.
- Exponential.
- Smith Parlange.
- Soil Moisture Accounting (SMA).
- Gridded variants for selected methods in the application.

**Source:** [HEC-HMS Available Loss Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/canopy-surface-infiltration-and-runoff-volume/infiltration/available-loss-methods)

Recommended reuse/build decisions:

| HEC-HMS loss method | Existing implementation worth considering | Relationship to HEC-HMS | Recommended SparseHydro action |
|---|---|---|---|
| Initial and Constant | Numerous ad hoc implementations; no dependency needed | Equation is simple | Native exact kernel in MVP |
| Deficit and Constant | No compelling package identified | HEC semantics matter for continuous state | Native exact kernel, Tier 2 |
| Green-Ampt | EPA SWMM; many educational implementations | Same theory, not guaranteed HMS-identical numerically | Native HEC-compatible kernel for parity; expose SWMM version only through SWMM backend |
| Layered Green-Ampt | NOAA-OWP LGAR-C | Closely related layered Green-Ampt-with-redistribution model, not an HMS clone | Offer LGAR-C as its own model/backend; implement HEC Layered G&A only if exact HMS parity is required |
| Linear Deficit and Constant | No strong standalone dependency identified | HEC-specific bookkeeping | Native exact kernel, Tier 2 |
| SCS Curve Number | SWMM, jHECHMS, many packages | Common theory but event/continuous semantics differ | Native exact HEC event kernel; evaluate jHECHMS for continuous variant after parity tests |
| Exponential | No strong production dependency identified | Compact HEC method | Native exact kernel, Tier 2 |
| Smith-Parlange | Research/educational code exists but no mature pip dependency identified in this survey | Exact time-stepping matters | Native exact kernel only if demanded; strong validation suite |
| Soil Moisture Accounting | HEC-HMS method is a specific conceptual model | No complete exact Python implementation identified | Tier 2/3 native kernel; likely a Rust hotspot after reference implementation |

NOAA-OWP's LGAR-C is an especially interesting high-performance future adapter: it is C++, Apache-2.0, actively maintained, and implements layered Green-Ampt with redistribution. It should be offered under its own scientifically honest model ID rather than mislabeled as HEC-HMS Layered Green-Ampt.

**Source:** [NOAA-OWP repositories / LGAR-C](https://github.com/NOAA-OWP)

### 6.5 Direct-runoff transforms and unit hydrographs

HEC-HMS currently lists eight transform methods, but two are deliberately outside SparseHydro's hydrology-only boundary. The in-scope transforms are:

- User-Specified Unit Hydrograph.
- User-Specified S-Graph.
- Snyder Unit Hydrograph.
- SCS Unit Hydrograph.
- Clark Unit Hydrograph.
- ModClark.

Excluded:

- Kinematic Wave.
- 2D Diffusion Wave.

**Source:** [HEC-HMS Available Transform Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/transform/available-transform-methods)

Recommended implementation plan:

| Transform | Reuse candidate | Assessment | Recommendation |
|---|---|---|---|
| User-specified UH | Generic convolution | Trivial and transparent | Native MVP |
| User-specified S-Graph | Generic S-curve conversion/convolution | Small method | Native Tier 2 |
| SCS UH | Many implementations, including older PyFlo | PyFlo is too old to be a production dependency; equation is small | Native exact kernel; use external implementations for cross-checks only |
| Snyder UH | No compelling modern dependency needed | Small, well documented | Native exact kernel |
| Clark UH | `jHECHMS`; existing SparseHydro UH concepts | jHECHMS claims native HEC-HMS algorithm but is new | Native exact kernel in SparseHydro; use jHECHMS as an independent parity/performance comparator |
| ModClark | No mature exact standalone package identified | HEC-specific gridded time-area transform | Tier 2/3 implementation after Clark; optimize gridded mapping/caching carefully |

HEC-HMS explicitly characterizes Clark as a mature method used successfully in many studies. That makes it a high-priority first-party composite building block.

**Source:** [HEC-HMS Transform applicability](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/transform/applicability-and-limitations-of-transform-models)

### 6.6 Baseflow

HEC-HMS current baseflow families are:

- Constant Monthly.
- Recession / Exponential Recession.
- Bounded Recession.
- Linear Reservoir.
- Nonlinear Boussinesq.

These are generally compact enough that adding a large runtime dependency is not justified.

| Baseflow method | Reuse candidate | Recommendation |
|---|---|---|
| Constant Monthly | None needed | Native |
| Recession | Many generic formulations | Native exact HEC semantics |
| Bounded Recession | HEC-specific monthly limiting | Native |
| Linear Reservoir | jHECHMS and many conceptual packages | Native reference kernel; optionally compare to jHECHMS |
| Nonlinear Boussinesq | Generic groundwater literature | Native only if demanded; validate carefully |

**Sources:**

- [HEC-HMS baseflow applicability](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/baseflow/applicability-and-limitations-of-baseflow-models)
- [HEC-HMS Nonlinear Boussinesq](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/baseflow/nonlinear-boussinesq-model)

### 6.7 Potential evapotranspiration and evapotranspiration forcing

HEC-HMS currently provides seven ET methods:

- Hamon.
- Hargreaves.
- Priestley-Taylor.
- Penman-Monteith.
- Monthly Average.
- Specified ET.
- Annual ET.

This is a strong case for **reuse rather than reimplementation**. The current `pyet` package implements 18 PET methods, including Penman-Monteith, FAO-56, Priestley-Taylor, and other well-established formulations, and states that many methods are benchmarked against literature/reference results.

Recommendation:

- Add `sparsehydro[pet]` using `pyet`.
- Create a SparseHydro `PETAdapter` that standardizes forcing/output units and method names.
- For a method marketed as `hec-hms:penman-monteith`, validate exact HEC equation conventions and subdaily redistribution against HEC-HMS rather than assuming every Penman-Monteith implementation is identical.
- Implement Monthly Average, Specified, and Annual ET directly because they are mostly data application rules rather than a reason to add another dependency.

NOAA-OWP also maintains C/BMI PET functions including Penman-Monteith and Priestley-Taylor with unit tests. Those are attractive future high-performance backends, especially if a broader NOAA-BMI integration is built.

**Sources:**

- [HEC-HMS Available ET Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/evaporation-and-transpiration/available-evaporation-and-transpiration-methods)
- [pyet on PyPI](https://pypi.org/project/pyet/)
- [NOAA-OWP PET BMI](https://github.com/NOAA-OWP/evapotranspiration)

### 6.8 Snow accumulation and melt

HEC-HMS currently documents:

- Temperature Index.
- Gridded Temperature Index.
- Hybrid / Radiation-derived Temperature Index.
- Energy Budget.
- Gridded Energy Budget.

**Source:** [HEC-HMS Available Snow Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/available-snow-accumulation-and-melt-methods)

Reuse opportunities are stronger here than for several HMS-specific loss methods:

| HEC-HMS snow family | Candidate | Relationship | Recommendation |
|---|---|---|---|
| Temperature Index | HEC equation docs; jHECHMS ATI snow; NOAA Snow17 | jHECHMS may be closest in Python; Snow17 is a different NWS operational temperature-index model | Keep `snow17` as its own model; evaluate jHECHMS for HEC-like parity; implement exact HMS version only if needed |
| Hybrid / RTI | Original RTI literature/source where available | HEC explicitly documents differences from original RTI | Do not silently substitute; later exact HEC-compatible implementation if demand warrants |
| Energy Budget | Utah Energy Balance (UEB) C++/Fortran source | HEC says its Energy Budget method is based on UEB | Strong reuse candidate, but validate every HEC modification and parameter convention |
| Gridded Energy Budget | UEB grid/parallel source | Conceptually close | Future compiled adapter; not an MVP dependency |

The UEB project has an MIT-licensed C++ implementation and a long research history. Because HEC-HMS explicitly states that its Energy Budget method is based on UEB, this is preferable to writing an energy-balance snow model from scratch. The correct product naming should still distinguish `ueb` from `hec-energy-budget` unless compatibility has been demonstrated.

NOAA Snow17 is also valuable because it is derived from the long-used NWS operational Snow17 model. Its current NextGen repository labels that port beta but states that it validates against the original operationally used repository. It is scientifically valuable as a distinct snow model, not as an HMS-equivalent alias.

**Sources:**

- [HEC-HMS Energy Budget Method](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/energy-budget-method)
- [HEC-HMS Hybrid Snow Method](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/hybrid-snow-method)
- [UEB C++ source](https://github.com/dtarb/UEB)
- [NOAA-OWP Snow17](https://github.com/NOAA-OWP/snow17)

### 6.9 Precipitation and design-storm methods

HEC-HMS currently documents these precipitation families:

Historical storm methods:

- Gage Weights.
- Gridded Precipitation.
- Interpolated Precipitation.
- Inverse Distance.
- MetSim Precipitation.
- Specified Hyetograph.

Design/hypothetical storm methods:

- Frequency Storm.
- HMR 52 Storm.
- Hypothetical Storm, including area-dependent, SCS, and user-specified patterns.
- Standard Project Storm.

These should live under `sparsehydro.meteorology`, not under the model registry as complete `IModel`s.

Recommended modules:

```text
sparsehydro.meteorology.gages
sparsehydro.meteorology.interpolation
sparsehydro.meteorology.frequency_storm
sparsehydro.meteorology.design_storm
sparsehydro.meteorology.dad
sparsehydro.meteorology.dar
```

Use xarray/Dask only through the optional `grid` extra for large gridded products.

**Source:** [HEC-HMS Precipitation Available Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/meteorology/precipitation/precipitation-available-methods)

### 6.10 Hydrologic routing: include only genuinely hydrologic methods

HEC-HMS currently lists eight channel routing methods. For SparseHydro's hydrology-only scope, include:

- Lag.
- Lag and K.
- Modified Puls, when used as storage routing with a supplied storage-outflow relationship.
- Muskingum.
- Straddle Stagger.

Exclude:

- Kinematic Wave.
- Muskingum-Cunge.
- Normal Depth.

The latter group introduces hydraulic/channel-geometry solution concepts that are outside the intended product boundary.

Recommended implementation:

| Method | Recommendation |
|---|---|
| Lag | Native; trivial and fast |
| Lag and K | Native; stateful hydrologic storage routing |
| Muskingum | Native; compact and widely used |
| Straddle Stagger | Native; compact translation/attenuation method |
| Modified Puls | Native generic level-pool/storage routing from user-supplied curves; do not implement hydraulic structure equations in core |

**Sources:**

- [HEC-HMS Available Channel Routing Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/channel-flow/available-channel-routing-methods)
- [HEC-HMS Lag and K](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/channel-flow/lag-and-k-model)
- [HEC-HMS Straddle Stagger](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/channel-flow/straddle-stagger-model)

### 6.11 Reservoir hydrologic routing

Keep only the hydrologic/storage side:

- Outflow Curve routing from a supplied storage-discharge or elevation-discharge relationship.
- Specified Release.
- Rule-based operations only when releases are treated as prescribed/decision logic on storage and not as first-party hydraulic structure calculations.

Do not make culvert/orifice/spillway hydraulics part of SparseHydro core.

**Source:** [HEC-HMS Reservoir Routing and Storage Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/reservoir-modeling/available-reservoir-routing-and-storage-methods)

---

## 7. Major hydrologic model families outside HEC-HMS

A one-stop shop should not be an HMS compatibility project. It should expose important model families that hydrologists actually use.

### 7.1 Urban stormwater and wastewater hydrology

#### Existing SparseHydro RDII

Keep and improve the existing IA + RTK/UH family. Add stable IDs such as:

```text
rdii-rtk
rdii-gamma
rdii-nash
```

The current RDII implementation remains a first-party wastewater hydrology model, not the architecture for all other models.

#### EPA SWMM hydrology

High priority external backend because:

- EPA maintains the model.
- The computational engine is C.
- `swmm-toolkit` exposes the engine through compiled Python wheels.
- PySWMM provides a higher-level Python interface.
- It covers widely used urban hydrologic concepts including subcatchment runoff, multiple infiltration methods, groundwater, snow, LID hydrologic storage, and RDII-related workflows.

Recommended integration mode: `SWMMHydrologyModel(IModel)` with a strict whitelist of hydrologic parameters/outputs.

### 7.2 HBV, GR4J, GR6J, and GSM-Socont via hydrobricks

`hydrobricks` is one of the strongest optional dependency candidates found:

- Modular hydrologic framework.
- MIT license.
- Active 2026 releases.
- C++ core with Python package.
- Current prebuilt models include GR4J, GR6J, HBV-96, and GSM-Socont.
- Current PyPI distributions include compiled wheels for Windows and manylinux x86-64 across current Python versions.

Recommended extra:

```bash
pip install "sparsehydro[hydrobricks]"
```

Recommended IDs:

```text
hbv96
gr4j
gr6j
gsm-socont
```

**Sources:**

- [hydrobricks on PyPI](https://pypi.org/project/hydrobricks/)
- [hydrobricks models](https://hydrobricks.readthedocs.io/en/latest/doc/models.html)

### 7.3 PRMS process models via USGS pywatershed

`pywatershed` is a USGS Python package intended to modernize important legacy hydrologic models, particularly PRMS and its role in GSFLOW. It is scientifically authoritative and useful for process-level experimentation.

Recommendation: optional `prms` backend after compatibility CI confirms the supported Python-version range. Do not place it in a universal meta-extra until its interpreter constraints match SparseHydro's supported matrix.

**Source:** [pywatershed on PyPI](https://pypi.org/project/pywatershed/)

### 7.4 Raven / RavenPy

Raven is a C++ hydrologic modeling framework designed around combining hydrologic processes and emulating multiple conceptual model structures. RavenPy provides Python-side configuration, calibration, and evaluation support. The core Raven repository is active and had a 2026 v4.12 release.

Recommendation: optional `raven` engine adapter. It is broad enough to add significant model coverage without embedding all of Raven's internal process architecture into SparseHydro.

**Sources:**

- [Raven core](https://github.com/CSHS-CWRA/RavenHydroFramework)
- [RavenPy on PyPI](https://pypi.org/project/ravenpy/)

### 7.5 SuperflexPy

SuperflexPy is a production/stable flexible conceptual hydrologic modeling framework. It is a good optional backend for research-oriented users who want to construct model structures rather than select only fixed named models.

Recommendation: optional `superflex` backend, not a core dependency.

**Source:** [SuperflexPy on PyPI](https://pypi.org/project/superflexpy/)

### 7.6 HydPy

HydPy is an active hydrologic modeling system that explicitly uses Cython-based translation/compilation for performance and supports multithreading. That is attractive for calibration workloads. Current PyPI artifacts observed in this research include Windows wheels and a source distribution, so platform installability needs to be tested before it is included in a meta-extra.

Recommendation: advanced optional backend with platform-gated CI.

**Source:** [HydPy on PyPI](https://pypi.org/project/HydPy/)

### 7.7 NOAA-OWP / NextGen process kernels

NOAA-OWP maintains several scientifically valuable compiled hydrologic modules with Basic Model Interface support, including:

- CFE conceptual rainfall-runoff model in C.
- LGAR-C layered Green-Ampt-style infiltration/runoff in C++.
- Sac-SMA in Fortran.
- Snow17 in Fortran.
- PET methods in C.

These are excellent future backends because they are modular and compiled. The main current packaging issue is that they are not all turnkey PyPI wheel dependencies. A future SparseHydro project could either:

1. provide BMI adapters to user-installed builds, or
2. create a separately maintained wheel package that builds legally redistributable NOAA kernels into tested Python extensions.

Do not copy them into SparseHydro casually. Preserve their licenses, provenance, and model identities.

**Sources:**

- [NOAA-OWP repositories](https://github.com/orgs/NOAA-OWP/repositories)
- [Sac-SMA](https://github.com/NOAA-OWP/sac-sma)
- [Snow17](https://github.com/NOAA-OWP/snow17)
- [PET BMI](https://github.com/NOAA-OWP/evapotranspiration)

### 7.8 Other common hydrologic methods that deserve native support

Even if they are not all HEC-HMS methods, a one-stop stormwater/watershed package should eventually include:

- Rational Method for peak-flow sizing.
- Modified Rational hydrograph variants where a documented convention is selected.
- NRCS/TR-55-style Curve Number workflows and standard temporal distributions.
- Nash cascade / gamma unit hydrograph.
- Linear and nonlinear reservoir cascades.
- TOPMODEL-family adapter if a trustworthy maintained implementation is selected.
- SAC-SMA via NOAA rather than a fresh rewrite.
- CFE via NOAA rather than a fresh rewrite.
- HBV/GR family through hydrobricks rather than a fresh rewrite.
- PRMS through pywatershed rather than a fresh rewrite.

The guiding rule is: **native implementation for small transparent kernels; backend adapter for large established model systems.**

---

## 8. SCE-UA: add it as a first-class hydrology solver

### 8.1 Does SparseHydro already include SCE-UA?

**No, not in the current documented solver set.** SparseHydro currently documents:

- NSGA-II through pymoo.
- SMPSO/OMOPSO particle swarm through Platypus.
- SciPy differential evolution.
- SciPy L-BFGS-B.
- Generic Platypus algorithms.

SCE-UA is not listed in the current package workflow, solver hierarchy, or installation options.

**Source:** [SparseHydro documentation](https://coc-msd.github.io/SparseHydro/)

HEC-HMS itself also does not currently list SCE-UA as one of its normal optimization search methods; current HEC-HMS documentation lists Univariate, Simplex/Nelder-Mead, and Differential Evolution. That makes SCE-UA an important place where SparseHydro can be more hydrology-focused than HMS rather than merely copying HMS.

**Source:** [HEC-HMS optimization search methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/optimization/applicability-and-limitations-of-optimization-search-methods)

### 8.2 Why SCE-UA belongs in the package

SCE-UA was specifically developed for global calibration of watershed models and remains common in hydrologic calibration workflows. SPOTPY's documentation describes SCE-UA as one of the widely used hydrologic optimization algorithms, and provides a hydrologic-model calibration example.

**Sources:**

- [SPOTPY algorithm guide](https://spotpy.readthedocs.io/en/latest/Algorithm_guide/)
- [SPOTPY SCE-UA hydrology calibration example](https://spotpy.readthedocs.io/en/latest/Calibration_with_SCE-UA/)

### 8.3 Existing implementations

#### SPOTPY

Strengths:

- Production/stable PyPI classification.
- Peer-reviewed project.
- Long release history.
- Version 1.6.7 released in February 2026.
- SCE-UA is a core advertised algorithm.
- Hydrology is an explicit package domain.
- MIT license.

Weaknesses for direct SparseHydro use:

- SPOTPY brings its own model/setup/database abstractions.
- Wrapping SparseHydro inside SPOTPY's outer calibration architecture would duplicate concepts SparseHydro already has.
- It is better used as a scientifically mature reference implementation or optional backend than as the new central abstraction.

**Source:** [SPOTPY on PyPI](https://pypi.org/project/spotpy/)

#### `sceua` Python package

Strengths:

- Lightweight API centered directly on SCE-UA minimization.
- NumPy/SciPy implementation.
- Hydrologic calibration is the stated use case.
- Supports parallel objective evaluation.
- MIT license.

Weaknesses:

- Very young relative to SPOTPY.
- Current PyPI release observed in this research is 0.1.0 from March 2025.
- It includes algorithmic modifications beyond the original SCE-UA formulation, so behavior should be made explicit rather than silently called canonical Duan SCE-UA.

**Source:** [sceua on PyPI](https://pypi.org/project/sceua/)

### 8.4 Recommended SCE-UA implementation strategy

Create a stable first-party SparseHydro class immediately:

```python
solver = SCESolver(
    backend="sceua",
    n_complexes=5,
    max_evaluations=50_000,
    seed=42,
)
```

The public `SCESolver` API belongs to SparseHydro even if the first implementation delegates to another package.

#### Phase A: reference-backed adapter

- Add `[sce]` extra using `sceua`.
- Add `[spotpy]` extra primarily for scientific cross-validation and users who explicitly want that implementation.
- Build canonical tests on Rosenbrock, Ackley, Griewank, and a small hydrologic calibration benchmark such as HYMOD.
- Compare convergence, reproducibility, bounds handling, evaluation counts, and seeds between `sceua` and SPOTPY.

#### Phase B: decide whether to internalize

If dependency overhead or integration limitations are material, implement a first-party canonical Duan SCE-UA core using the published algorithm and keep SPOTPY as an independent regression reference. This is a much smaller and more defensible implementation project than recreating an entire hydrologic model engine.

#### Phase C: optimize only if justified

The expensive part of calibration is usually the hydrologic model evaluation, not sorting/shuffling complexes. Do not port SCE-UA to Rust before profiling. If SCE-UA overhead is significant for extremely fast native models, move the population bookkeeping to the existing Rust kernel layer while keeping candidate evaluation in the common executor.

### 8.5 Single-objective versus multi-objective

SCE-UA should primarily be a **single-objective global optimizer** in SparseHydro. Do not force it into the current Pareto-style API as though it were NSGA-II.

Recommended result behavior:

```python
result.best_x
result.best_f
result.history
result.n_evaluations
```

The common `CalibrationResult` can still support both single- and multi-objective result types, but should make that distinction explicit.

For true multi-objective hydrologic calibration, retain NSGA-II and the current multi-objective machinery.

---

## 9. Depth-Area-Duration (DAD) and Depth-Area-Reduction (DAR)

### 9.1 Yes, DAD belongs in the one-stop hydrology product

DAD analysis is not a rainfall-runoff model. It is meteorologic/storm-analysis preprocessing that produces the relationship among precipitation depth, storm area, and duration. HEC-MetVue describes DAD as important for characterizing flood-producing storms and generating a family of depth-area curves for different durations.

Therefore DAD should **not** inherit `IModel`.

Recommended location:

```text
sparsehydro.meteorology.dad
sparsehydro.meteorology.dar
```

Recommended public API:

```python
from sparsehydro.meteorology import DADAnalyzer

result = DADAnalyzer(
    durations=[1, 2, 3, 6, 12, 24, 48, 72],
    method="maximum-volume",
    constrain=False,
).compute(precip_grid)
```

### 9.2 HEC-MetVue behavior to support

HEC-MetVue documents two important curve-selection modes:

- **Maximum Volume:** select the depth-exceedance-area curve for the time window that produces the maximum precipitation volume for that duration.
- **Envelope Curve:** construct an envelope from the candidate curves for that duration.

It also supports:

- Treating gridded values as cell averages or discrete point values.
- Constraining shorter durations to occur inside the selected longer-duration windows or leaving durations unconstrained.
- Producing one final average Depth-Area curve for each duration.

**Sources:**

- [HEC-MetVue DAD overview](https://www.hec.usace.army.mil/confluence/metdoc/metum/3.2/processing-data/depth-area-duration)
- [HEC-MetVue DAD computation details](https://www.hec.usace.army.mil/confluence/cwmsdocs/metum/3.3.0/depth-area-duration-computations-139731977.html)
- [HEC-MetVue DAD computation tool](https://www.hec.usace.army.mil/confluence/metdoc/metum/3.1/processing-data/depth-area-duration-computation-tool)

### 9.3 No strong dedicated Python dependency was identified

The package/repository survey did not identify a mature, widely adopted standalone Python DAD package that is an obvious dependency for HEC-MetVue-style DAD analysis. This is a good candidate for a first-party SparseHydro utility because:

- The computation is well defined.
- It is independent of a rainfall-runoff solver.
- The data structures naturally fit NumPy/xarray.
- It can be validated directly against HEC-MetVue examples.
- Performance can be engineered around arrays rather than GUI/TIN workflows.

### 9.4 DAD algorithm design

For gridded cell-average data:

1. Receive precipitation increments `P[t, y, x]` and grid-cell area `A[y, x]`.
2. For each requested duration, calculate moving accumulated precipitation using prefix sums rather than repeatedly summing windows.
3. For each candidate window, flatten valid cells.
4. Sort cells by accumulated depth descending.
5. Compute cumulative area and cumulative precipitation volume.
6. Convert cumulative volume / cumulative area to average depth as needed for the final Depth-Area relation.
7. Select the Maximum Volume curve or construct the Envelope curve.
8. If `constrain=True`, restrict shorter-duration candidate windows to the selected parent window according to documented HEC-MetVue behavior.
9. Return curves indexed by duration and area plus metadata indicating selected windows and methods.

Recommended output:

```python
<xarray.Dataset>
Dimensions:
    duration
    area
Data variables:
    average_depth_mm
    cumulative_volume_m3
    selected_start_time
    selected_end_time
Attributes:
    method
    constrained
    spatial_semantics
```

### 9.5 Performance plan for DAD

- Use temporal prefix sums or optimized rolling accumulation.
- Use contiguous arrays.
- Precompute cell areas and valid masks.
- Avoid pandas in the inner loop.
- Parallelize independent durations/windows at the executor level.
- Use NumPy partition/sort strategies where possible.
- Add Rust acceleration only after profiling large radar/AORC grids.
- Add optional Dask chunking for datasets that do not fit comfortably in memory.

### 9.6 DAD versus DAR

Keep the concepts separate:

- **DAD:** analyzes depth versus area versus duration for storms.
- **DAR:** expresses point-to-area or spatial depth-reduction relationships and can be derived/fitted from DAD information for design-storm applications.

HEC-HMS documentation includes workflows that use HEC-MetVue DAD tables to develop depth-area reduction curves and parametric area-reduction functions. SparseHydro should support both, but not conflate them.

**Sources:**

- [HEC-HMS: Creating Depth-Area Reduction Curves from gridded precipitation](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsguides/meteorologic-methods-in-hms/flow-frequency-simulation-options-in-hec-hms/creating-depth-area-reduction-curves-from-gridded-precipitation-data)
- [HEC-HMS Parametric Area Reduction](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/meteorology/precipitation/hypothetical-storm/parametric-area-reduction-with-fitting-tool)

---

## 10. Calibration architecture for hydrology

### 10.1 Support event and continuous calibration explicitly

A one-stop hydrology package must distinguish:

```text
Event calibration
- one or more storms
- optional antecedent-state parameters
- peak/timing/volume objectives

Continuous calibration
- long forcing record
- warm-up/spin-up
- state carryover
- water-balance objectives
- seasonal or flow-regime weighting
```

Recommended abstractions:

```python
Event(
    data=...,
    warmup=...,
    weight=1.0,
    metadata={...},
)

EventSet([...])

ContinuousWindow(
    data=...,
    warmup="365D",
    evaluation_period=(...),
)
```

### 10.2 Objectives

Keep existing NSE, KGE, MSE, and peak-weighted metrics, and add common hydrologic objectives/signatures:

- RMSE.
- MAE.
- Log-NSE or NSE on transformed flows.
- KGE variants where clearly named.
- Percent bias / volume bias.
- Peak-flow error.
- Time-to-peak error.
- Runoff-volume error.
- Low-flow error for continuous models.
- Flow-duration-curve error.
- Event-specific weighted composite objective.

Do not silently combine several metrics into one score. Composite objectives should have explicit names and weights.

### 10.3 Constraints

Hydrologic constraints should remain separate from optimizer-specific logic:

```text
0 <= CN <= 100
R1 + R2 + R3 <= 1
soil_capacity > 0
routing_K > 0
snow_threshold <= rain_threshold
```

The model should be able to declare both simple parameter bounds and nonlinear constraints.

### 10.4 Deterministic reproducibility

Every result should record:

- SparseHydro version.
- Canonical model ID and version.
- External backend package/version or executable version.
- Parameter names, units, bounds, and final values.
- Solver and solver version.
- Random seed.
- Objective definitions.
- Data hash or source metadata when available.
- Runtime platform.
- Any fallback from compiled to Python code.

---

## 11. External engine adapter contract

A small native equation and a large external model should look the same to the calibration layer, but their internals should not be forced to look the same.

### Native model

```python
class SCSCNClarkModel(IModel):
    def prepare(self, data):
        self._p = np.ascontiguousarray(data["precip_mm"])
        self._dt = ...
        self._obs_index = ...

    def predict(self):
        excess = scs_cn_kernel(self._p, self._theta)
        q = clark_kernel(excess, self._theta, self._dt)
        return q
```

### Engine adapter

```python
class SWMMHydrologyModel(IModel):
    def prepare(self, data):
        self._project = load_and_cache_project_once(...)
        self._parameter_handles = build_parameter_handles(...)
        self._output_handles = build_output_handles(...)

    def predict(self):
        apply_parameters_without_reparsing(self._project, self._theta)
        run_engine(self._project)
        return extract_hydrologic_outputs(self._project)
```

### HEC-HMS adapter

Because HEC-HMS is an external Java application, optimize the adapter around persistent setup where feasible:

- Generate the Jython control script once.
- Reuse project and run definitions.
- Change only parameters required by the candidate.
- Minimize process/JVM startup overhead.
- If a stable supported in-process Java API path proves reliable, evaluate it; otherwise prefer the documented headless scripting interface.
- Never treat HEC-HMS as the primary high-throughput backend when an equivalent native/compiled kernel is available.

---

## 12. Recommended source tree

```text
sparsehydro/
  __init__.py

  core/
    model.py                 # IModel and lifecycle
    components.py            # process protocols
    parameters.py            # ScalarParameter / VectorParameter / schemas
    registry.py              # built-ins + aliases + canonical IDs
    plugins.py               # entry-point discovery
    execution.py             # serial/thread/process executors
    forcing.py               # canonical forcing schemas
    events.py                # Event, EventSet, ContinuousWindow
    serialization.py         # reproducible configs/results

  kernels/
    loss/
    transform/
    baseflow/
    snow/
    routing/
    reservoir/

  meteorology/
    gages.py
    interpolation.py
    design_storm.py
    frequency_storm.py
    dad.py
    dar.py

  models/
    composite.py
    rdii/
    stormwater/
    conceptual/

  backends/
    swmm.py
    hec_hms.py
    hydrobricks.py
    pywatershed.py
    raven.py
    hydpy.py
    superflex.py
    noaa_bmi.py
    jhechms.py

  calibration/
    problem.py
    result.py
    constraints.py
    objectives.py

  solvers/
    base.py
    nsga2.py
    pso.py
    scipy.py
    platypus.py
    sce.py

  visualization/
```

If Rust acceleration is added inside the main distribution, use a mixed Python/Rust layout such as:

```text
Cargo.toml
src/
  rust/
    lib.rs
    loss.rs
    snow.rs
    dad.rs
python/
  sparsehydro/
    ...
```

or the equivalent layout chosen by maturin. The exact directory arrangement is less important than one rule: **the Python API must not expose Rust implementation details.**

---

## 13. Self-contained core versus optional add-ons

The most coherent product policy is:

### Base `pip install sparsehydro`

Should include:

- `IModel`, calibration, constraints, objectives, serialization.
- Core solvers that have lightweight dependencies.
- First-party hydrologic kernels.
- RDII models that do not require optional heavy optimization packages.
- DAD/DAR NumPy implementations.
- A pure-Python/NumPy correctness fallback for all first-party kernels.
- Ideally, official wheels also contain the compiled Rust acceleration module transparently.

A normal user should not have to install a compiler to obtain the fast path from an official wheel.

### Optional extras

Should add model ecosystems or heavy special-purpose dependencies:

```text
sparsehydro[swmm]
sparsehydro[pet]
sparsehydro[sce]          # initially, while SCE backend is external
sparsehydro[hydrobricks]
sparsehydro[prms]
sparsehydro[raven]
sparsehydro[hydpy]
sparsehydro[superflex]
sparsehydro[jhechms]
sparsehydro[grid]
sparsehydro[torch]
sparsehydro[platypus]
sparsehydro[hms]          # adapter helpers only
```

### Recommendation on the Rust fast path

Because performance is a core requirement, the eventual preferred state is **not** `pip install sparsehydro[fast]`. The fast first-party kernels should ship in normal SparseHydro wheels. An optional `[fast]` extra creates two classes of users and makes the supposedly normal installation the slow one.

Retain a NumPy fallback for:

- unsupported platforms,
- debugging,
- scientific parity tests,
- source transparency.

The package can report which backend is active:

```python
sparsehydro.runtime_info()
# {
#   "kernel_backend": "rust",
#   "fallback_available": True,
#   ...
# }
```

---

## 14. Build-versus-wrap roadmap

### Phase 0 - architecture cleanup and benchmark harness

Before adding dozens of models:

1. Freeze the `IModel` contract and document external-backend expectations.
2. Add registry/factory with lazy imports.
3. Add plugin entry points.
4. Add canonical parameter/forcing schemas.
5. Add `evaluate_batch` and execution abstraction.
6. Add reproducibility metadata.
7. Build benchmark fixtures and golden-test infrastructure.
8. Add explicit single-objective result support.

This prevents every new backend from inventing a different API.

### Phase 1 - high-value one-stop MVP

Implement or wrap:

**First-party native:**

- Existing RDII/RTK family.
- Initial & Constant loss.
- SCS Curve Number event loss.
- Green-Ampt HEC-compatible event loss.
- Simple Canopy.
- Simple Surface.
- SCS UH.
- Snyder UH.
- Clark UH.
- User-specified UH.
- Linear Reservoir baseflow.
- Recession baseflow.
- Lag hydrologic routing.
- Muskingum hydrologic routing.
- DAD and DAR utilities.
- Rational Method.

**External backends:**

- SWMM hydrology through PySWMM/swmm-toolkit.
- pyet for PET methods.
- hydrobricks for HBV-96/GR4J/GR6J/GSM-Socont.

**Optimization:**

- `SCESolver` public API with a validated external SCE backend.
- Existing NSGA-II, PSO, SciPy methods.
- Batch candidate execution.

This phase alone would give SparseHydro much broader practical coverage than an HMS-only clone.

### Phase 2 - continuous hydrology and institutional models

Add:

- Deficit & Constant.
- Linear Deficit & Constant.
- Exponential loss.
- HEC-style Soil Moisture Accounting reference implementation.
- Constant Monthly and Bounded Recession baseflow.
- Straddle Stagger and Lag-and-K routing.
- Modified Puls level-pool/storage routing from supplied curves.
- User S-Graph.
- ModClark.
- Multi-event and continuous calibration with warm-up periods.
- pywatershed/PRMS backend.
- SuperflexPy backend.
- Raven backend.
- NOAA CFE, Sac-SMA, Snow17, LGAR-C adapters where packaging is supportable.
- First Rust ports of measured hot loops.

### Phase 3 - specialized/gridded process parity

Add only when actual projects justify it:

- Layered Green-Ampt exact HEC compatibility if LGAR-C cannot satisfy the use case.
- Smith-Parlange.
- Dynamic Surface.
- Dynamic Canopy.
- HEC Temperature Index exact compatibility.
- Hybrid/RTI snow.
- UEB-based Energy Budget adapter and HEC compatibility layer.
- Gridded variants and exact ModClark parity.
- HEC-HMS external adapter as reference/interoperability backend.
- DAD point/TIN compatibility mode if exact HEC-MetVue parity is required.

### Phase 4 - performance hardening

- Identify the top CPU hotspots using realistic calibration workloads.
- Port only those kernels to Rust.
- Add native batch APIs where beneficial.
- Add zero-copy NumPy/Rust array interfaces where practical.
- Add process-pool orchestration for external models.
- Add benchmark regression gates in CI.

---

## 15. Master implementation matrix

Ratings below are recommendations for SparseHydro architecture, not claims that two packages with similar method names are mathematically identical.

| Domain / role | Method or model | HEC-HMS? | Best current implementation candidate | Core language | Package / deployment status | Performance outlook | Scientific / maintenance confidence | SparseHydro integration | Priority / recommendation |
|---|---|---:|---|---|---|---|---|---|---|
| Wastewater hydrology | RDII RTK | Existing SparseHydro | SparseHydro native | Python/NumPy | Already in project | High after array cleanup | High for current project scope, validate further | Native `IModel` | **Keep / improve - P0** |
| Wastewater hydrology | Gamma/Nash UH RDII | Partial current concepts | SparseHydro native | Python/NumPy | Self-contained | High | High if equations tested | Native component | **P1** |
| Urban hydrology | SWMM subcatchment runoff | No | EPA SWMM + PySWMM + swmm-toolkit | C + Python | Strong pip wheel story | Very high | **Very high**: EPA engine, active toolkit | Engine adapter `IModel`; hydrology whitelist | **Top external backend - P1** |
| Canopy | Simple Canopy | Yes | Native | NumPy/Rust if needed | Self-contained | Very high | High after HMS golden tests | Component | **P1** |
| Canopy | Dynamic Canopy | Yes | Native later | NumPy/Rust | Self-contained | High | Needs HMS parity work | Component | P3 |
| Surface | Simple Surface | Yes | Native | NumPy | Self-contained | Very high | High | Component | **P1** |
| Surface | Dynamic Surface | Yes | Native later | NumPy/Rust | Self-contained | High | HEC-specific; needs golden tests | Component | P3 |
| Loss | Initial & Constant | Yes | Native | NumPy | Self-contained | Very high | High | Component | **P1** |
| Loss | Deficit & Constant | Yes | Native | NumPy/Rust | Self-contained | High | High after continuous-state tests | Component | P2 |
| Loss | Linear Deficit & Constant | Yes | Native | NumPy/Rust | Self-contained | High | Needs HMS parity | Component | P2 |
| Loss | Green-Ampt | Yes | Native HEC-compatible; SWMM is independent alternative | NumPy/Rust; SWMM C | Core + optional SWMM | Very high | High if HMS reference tests used | Component + SWMM backend option | **P1** |
| Loss | Layered Green-Ampt | Yes | NOAA LGAR-C as separate model | C++ | Not yet turnkey universal PyPI backend | Very high | High institutional credibility | BMI/compiled adapter | **Reuse as `lgar-c`; HEC exact P3** |
| Loss | SCS Curve Number | Yes | Native HEC event version; jHECHMS for comparison | NumPy/Rust/JAX | Self-contained; jHECHMS optional | Very high | High after exact semantics testing | Component | **P1** |
| Loss | Exponential | Yes | Native | NumPy/Rust | Self-contained | High | Needs HMS golden tests | Component | P2 |
| Loss | Smith-Parlange | Yes | No strong turnkey dependency found | NumPy/Rust | Self-contained | High with compiled loop | Needs careful verification | Component | P3 |
| Continuous water balance | HEC Soil Moisture Accounting | Yes | Native exact implementation | NumPy then Rust | Self-contained | Medium in Python; high in Rust | Needs extensive HMS validation | Component/model | **P2/P3** |
| Transform | User UH | Yes | Native convolution | NumPy | Self-contained | Very high | High | Component | **P1** |
| Transform | User S-Graph | Yes | Native | NumPy | Self-contained | Very high | High | Component | P2 |
| Transform | SCS UH | Yes | Native | NumPy/Rust optional | Self-contained | Very high | High | Component | **P1** |
| Transform | Snyder UH | Yes | Native | NumPy/Rust optional | Self-contained | Very high | High | Component | **P1** |
| Transform | Clark UH | Yes | Native exact; jHECHMS comparator | NumPy/Rust/JAX | Core + optional jHECHMS | Very high | High with HMS + jHECHMS cross-check | Component | **P1** |
| Transform | ModClark | Yes | Native later | NumPy/Rust | Core + `grid` | High if time-area map cached | Needs gridded HMS golden cases | Component/model | P2/P3 |
| Baseflow | Constant Monthly | Yes | Native | NumPy | Self-contained | Very high | High | Component | P2 |
| Baseflow | Recession | Yes | Native | NumPy | Self-contained | Very high | High | Component | **P1** |
| Baseflow | Bounded Recession | Yes | Native | NumPy | Self-contained | Very high | HEC-specific | Component | P2 |
| Baseflow | Linear Reservoir | Yes | Native; jHECHMS comparator | NumPy/Rust/JAX | Core + optional jHECHMS | Very high | High | Component | **P1** |
| Baseflow | Nonlinear Boussinesq | Yes | Native if demanded | NumPy/Rust | Self-contained | High | More specialized; needs validation | Component | P3 |
| PET | Hamon | Yes | pyet or small native parity layer | Python/NumPy | `sparsehydro[pet]` | High | Strong package + HMS validation needed for exact parity | Adapter/component | **P1** |
| PET | Hargreaves | Yes | pyet | Python/NumPy | `pet` extra | High | Strong | Adapter/component | **P1** |
| PET | Priestley-Taylor | Yes | pyet; NOAA PET C alternative | Python or C | `pet`; future NOAA backend | High/very high | Strong | Adapter/component | **P1** |
| PET | Penman-Monteith | Yes | pyet; NOAA PET C alternative | Python or C | `pet`; future NOAA backend | High/very high | Strong, but exact convention must be named | Adapter/component | **P1** |
| Snow | HEC Temperature Index | Yes | jHECHMS candidate; native parity if necessary | NumPy/JAX/Rust | jHECHMS optional | High | jHECHMS new; HMS itself is reference | Component | P2/P3 |
| Snow | Snow17 | No | NOAA-OWP Snow17 | Fortran | Build/BMI adapter required | Very high | **High operational heritage**; current port says beta | External model | P2 |
| Snow | HEC Hybrid / RTI | Yes | Original RTI basis + HEC docs | Compiled/native TBD | No turnkey exact package found | High if compiled | HEC-specific differences explicit | Component | P3 |
| Snow | UEB Energy Budget | HEC based on UEB | UEB C++ source | C++ | Source build, no simple universal PyPI wheel | Very high | Strong research basis, MIT | External compiled adapter | **P3, reuse rather than rewrite** |
| Conceptual model | HBV-96 | No | hydrobricks | C++ + Python | Good Windows/Linux wheels | **Very high** | Active, modular, MIT | Backend `IModel` | **P1** |
| Conceptual model | GR4J | No | hydrobricks | C++ + Python | Good wheels | **Very high** | Strong model lineage, active package | Backend `IModel` | **P1** |
| Conceptual model | GR6J | No | hydrobricks | C++ + Python | Good wheels | **Very high** | Strong | Backend `IModel` | P1/P2 |
| Conceptual model | GSM-Socont | No | hydrobricks | C++ + Python | Good wheels | Very high | Strong | Backend `IModel` | P2 |
| Institutional watershed | PRMS processes | No | USGS pywatershed | Python | PyPI; interpreter matrix must be checked | Medium/high | **Very high institutional credibility** | Backend `IModel` | P2 |
| Flexible conceptual | Raven | No | Raven C++ + RavenPy | C++ + Python | External/core build + Python wrapper | Very high | Active 2026 release, research framework | Engine adapter | P2 |
| Flexible conceptual | SuperflexPy | No | SuperflexPy | Python/NumPy/Numba ecosystem | PyPI production/stable | Medium/high | High research credibility | Backend `IModel` | P2 |
| Flexible hydrology | HydPy | No | HydPy | Python/Cython | PyPI; current wheels observed mainly Windows | High | Active, documented | Backend `IModel` | P2/P3 depending platform |
| NOAA conceptual | CFE | No | NOAA-OWP CFE | C | BMI/source build | Very high | High institutional confidence | BMI adapter | P2 |
| NOAA conceptual | Sac-SMA | No | NOAA-OWP Sac-SMA | Fortran | BMI/source build | Very high | High model heritage | BMI adapter | P2 |
| Peak flow | Rational Method | No | Native | NumPy | Self-contained | Extremely high | Very mature method; document assumptions | Utility/model | **P1** |
| Design storm | Frequency Storm | Yes | Native meteorology utility | NumPy | Self-contained | Very high | Validate against HMS/NOAA inputs | Meteorology utility | P2 |
| Design storm | Hypothetical/SCS patterns | Yes | Native meteorology utility | NumPy | Self-contained | Very high | High if distribution conventions versioned | Meteorology utility | P2 |
| Storm analysis | DAD Maximum Volume | HEC-MetVue, not runoff model | Native | NumPy/Rust + optional xarray/Dask | Core + `grid` | High/very high | Validate against HEC-MetVue | Meteorology utility | **P1** |
| Storm analysis | DAD Envelope | HEC-MetVue | Native | NumPy/Rust + optional xarray/Dask | Core + `grid` | High/very high | Validate against HEC-MetVue | Meteorology utility | **P1** |
| Storm analysis | DAR / parametric area reduction | HMS workflows use it | Native fitting + existing optimizer | NumPy | Self-contained | Very high | Equations and conventions must be explicit | Meteorology utility | P2 |
| Hydrologic routing | Lag | Yes | Native | NumPy | Self-contained | Extremely high | High | Component | **P1** |
| Hydrologic routing | Lag and K | Yes | Native | NumPy/Rust | Self-contained | High | High with HMS golden tests | Component | P2 |
| Hydrologic routing | Muskingum | Yes | Native | NumPy/Rust | Self-contained | Very high | Mature | Component | **P1/P2** |
| Hydrologic routing | Straddle Stagger | Yes | Native | NumPy | Self-contained | Very high | HEC docs clear | Component | P2 |
| Storage routing | Modified Puls / level pool | Yes | Native using supplied curves | NumPy/Rust | Self-contained | High | Mature storage-routing concept | Component | P2 |
| Optimization | SCE-UA | No current SparseHydro solver | `sceua`; SPOTPY as reference | Python/NumPy | `sce` / `spotpy` extras initially | Optimizer overhead usually secondary | SPOTPY mature; `sceua` young | `ISolver` | **Add immediately - P0/P1** |
| Optimization | NSGA-II | Yes | Existing pymoo integration | Python/compiled internals | Existing | High | Strong | `ISolver` | Keep |
| Optimization | Differential Evolution | Yes | Existing SciPy | Compiled/Python | Existing | High | Strong | `ISolver` | Keep |
| Optimization | PSO | Yes | Existing Platypus | Python | Existing optional | Medium/high | Established | `ISolver` | Keep |
| HEC interoperability | Existing HEC-HMS project | External | Official HEC-HMS Jython/Java API | Java + Jython | Separate application required | Lower throughput than native kernels | **Authoritative compatibility reference** | External engine adapter | **P3/reference, not core compute engine** |

---

## 16. Validation strategy: the difference between "same name" and "same method"

The central scientific risk is assuming that an implementation called `green_ampt`, `curve_number`, `clark`, or `penman_monteith` is identical to HEC-HMS or another target engine. It may not be.

Every first-party method should have four layers of tests.

### 16.1 Equation tests

Use hand-calculable and published examples for:

- one-step state changes,
- limiting cases,
- zero rainfall,
- extreme rainfall,
- storage depletion,
- parameter-bound behavior,
- mass conservation where the method should conserve mass.

### 16.2 Golden-engine tests

For methods advertised as HEC-HMS-compatible:

1. Maintain tiny HEC-HMS test projects in a separate test-data area consistent with HEC's terms.
2. Pin the HEC-HMS version used for golden generation.
3. Export forcing and results.
4. Run the SparseHydro implementation on the same forcing/parameters.
5. Assert on hydrograph, cumulative volume, peak, timing, and internal states where available.
6. Document tolerances and why nonzero tolerances exist.

HEC-HMS should be treated as an oracle for compatibility, not as code to copy or decompile.

### 16.3 Cross-backend tests

When multiple implementations exist:

```text
NumPy reference vs Rust fast path
SparseHydro Clark vs jHECHMS Clark
SparseHydro PET adapter vs pyet reference cases
SWMM adapter result vs standalone SWMM result
UEB adapter vs UEB reference executable
```

### 16.4 Property tests

Examples:

- Total runoff cannot be negative.
- Unit-hydrograph ordinates integrate to the documented unit volume within discretization tolerance.
- Increasing a loss capacity should not increase runoff under otherwise identical conditions where monotonicity is expected.
- DAD average depth should generally not increase with increasing area for a properly constructed curve.
- Storage bookkeeping closes within tolerance.

### 16.5 Optimization solver tests

For SCE-UA and all stochastic solvers:

- Reproducible results with fixed seeds.
- Correct bounds.
- Correct evaluation counts.
- Deterministic objective handling.
- Convergence on standard analytic functions.
- Known hydrologic benchmark problem.
- Parallel and serial modes produce statistically/effectively equivalent results.

---

## 17. CI and release engineering

### Required CI matrix

At minimum:

```text
Core package
Windows x86-64
Linux x86-64
macOS x86-64 / arm64 as supported
Supported Python versions

Extras tested independently
[swmm]
[pet]
[sce]
[hydrobricks]
[prms]
[raven]
[hydpy]
[superflex]
[jhechms]
[grid]
[torch]
[platypus]
```

Do not test only `all-hydro`. Independent extras reveal dependency conflicts and missing import guards.

### Wheel smoke tests

For each release:

```bash
python -m pip install sparsehydro-*.whl
python -c "import sparsehydro; print(sparsehydro.runtime_info())"
```

Then one tiny predict/calibration smoke test.

### Performance regression suite

Track at least:

- evaluations per second,
- seconds per 10,000 candidate runs,
- memory peak,
- preparation time,
- model run time,
- objective time,
- solver-overhead percentage,
- parallel scaling efficiency.

Benchmark classes:

```text
1 event x 500 timesteps x 3 params
10 events x 2,000 timesteps x 8 params
continuous 1 year hourly x 10 params
continuous 10 years daily x 15 params
gridded DAD small/medium/large
SWMM hydrology small/medium project
```

Performance claims should be tied to these reproducible benchmarks rather than microbenchmarks of one equation.

---

## 18. Concrete API proposal

### 18.1 Simple named model

```python
from sparsehydro import Model

model = Model("scs-cn-clark")
```

### 18.2 Composed model

```python
model = Model.compose(
    canopy="simple-canopy",
    surface="simple-surface",
    loss="green-ampt",
    transform="clark",
    baseflow="linear-reservoir",
)
```

### 18.3 External hydrology backend

```python
model = Model(
    "swmm",
    input_file="urban.inp",
    scope="hydrology",
)
```

### 18.4 Parameter discovery

```python
model.parameters()
# name, value, units, hard_bounds, suggested_bounds, calibrate
```

### 18.5 One-call calibration

```python
result = model.calibrate(
    data=events,
    parameters={
        "loss.cn": (60, 95),
        "transform.tc_hr": (0.2, 6.0),
        "transform.storage_hr": (0.1, 12.0),
    },
    solver="sce-ua",
    objective="kge",
    seed=42,
)
```

This should be a facade over `CalibrationProblem`, not a second calibration implementation.

### 18.6 Advanced explicit workflow remains available

```python
problem = CalibrationProblem(...)
solver = SCESolver(...)
result = solver.solve(problem)
```

The one-stop API should make common work short without removing the lower-level architecture.

### 18.7 Registry introspection

```python
from sparsehydro import models

models.list()
models.info("hbv96")
models.available()
models.missing()
```

Example missing backend message:

```text
Model 'swmm' is registered but its optional dependency is not installed.
Install it with:

    pip install "sparsehydro[swmm]"
```

---

## 19. Specific implementation tickets

A practical first backlog could be:

### Architecture

- [ ] `ModelRegistry` with lazy import target strings.
- [ ] `Model()` factory/facade.
- [ ] Canonical model IDs and aliases.
- [ ] Entry-point plugin discovery.
- [ ] Component protocols.
- [ ] `CompositeModel`.
- [ ] Forcing schema metadata.
- [ ] `Event` / `EventSet` / `ContinuousWindow`.
- [ ] `evaluate_batch` fallback API.
- [ ] Executor abstraction.
- [ ] Reproducibility manifest in `CalibrationResult`.

### Solvers

- [ ] Add `SCESolver` interface.
- [ ] Add `sceua` backend.
- [ ] Add SPOTPY SCE-UA as validation/reference backend.
- [ ] Add single-objective result semantics.
- [ ] Standardize evaluation budgets, seeds, progress callbacks, and cancellation.

### First-party hydrology

- [ ] Initial & Constant.
- [ ] SCS CN.
- [ ] Green-Ampt.
- [ ] Simple Canopy.
- [ ] Simple Surface.
- [ ] SCS UH.
- [ ] Snyder UH.
- [ ] Clark UH.
- [ ] User UH.
- [ ] Recession baseflow.
- [ ] Linear Reservoir baseflow.
- [ ] Lag routing.
- [ ] Muskingum routing.
- [ ] Rational Method.

### Meteorology

- [ ] DAD Maximum Volume.
- [ ] DAD Envelope.
- [ ] Constrained/unconstrained durations.
- [ ] Cell-average gridded mode.
- [ ] Optional discrete-point mode.
- [ ] DAR conversion/fitting utilities.
- [ ] xarray/Dask optional support.

### External backends

- [ ] SWMM hydrology adapter.
- [ ] pyet adapter.
- [ ] hydrobricks adapter.
- [ ] pywatershed adapter.
- [ ] Raven adapter.
- [ ] NOAA BMI proof of concept.
- [ ] HEC-HMS headless reference adapter.

### Performance

- [ ] End-to-end benchmark harness before optimization work.
- [ ] Array-only model hot path.
- [ ] Cached structural artifacts.
- [ ] Batch candidate execution.
- [ ] Rust mixed-package proof of concept.
- [ ] Port only top two measured hotspots.

---

## 20. Decisions to make before coding

The following should be explicit project decisions rather than accidental behavior:

1. **What does "HEC-HMS-compatible" mean?** Recommended: pinned-version numerical parity within published tolerances for a documented test suite.
2. **Is the first-party Rust module mandatory in official wheels?** Recommended: yes once stable, with NumPy fallback retained.
3. **What is the minimum supported Python version?** Choose it based on the intersection of core dependencies and desired extras, not the oldest possible Python.
4. **Which extras are guaranteed in `all-hydro`?** Recommended: only portable, CI-proven dependencies.
5. **How are categorical method choices optimized?** Initially do not mix structural model selection into continuous parameter calibration; use explicit outer model comparison.
6. **How are warm-up states handled?** Make this part of event/continuous problem definitions.
7. **Can external engines run in parallel?** Each adapter must declare thread/process safety and whether multiple isolated model instances are required.
8. **What is the exact output contract?** Recommended: internal arrays for speed, user-facing pandas/xarray at the boundary.

---

## 21. Final recommendation

Do **not** make SparseHydro a Python reimplementation of HEC-HMS and do **not** make HEC-HMS the engine underneath every model.

Make SparseHydro the **hydrologic model and calibration orchestration layer**:

```text
                    SparseHydro
                         |
      +------------------+------------------+
      |                  |                  |
      v                  v                  v
 first-party          packaged           external
 fast kernels         backends           applications
      |                  |                  |
 SCS CN              SWMM C             HEC-HMS
 Clark               hydrobricks        (reference / interop)
 Snyder              pyet
 Green-Ampt          pywatershed
 RDII                Raven
 DAD/DAR             NOAA BMI
 ...                 ...
      \                  |                  /
       +-----------------+-----------------+
                         |
                       IModel
                         |
                 CalibrationProblem
                         |
      +------------------+------------------+
      |                  |                  |
    SCE-UA             NSGA-II          DE / PSO / etc.
```

The most important technical choices are:

- `IModel` remains the full-model boundary.
- Reusable hydrologic processes get smaller component protocols.
- A lazy registry provides the one-argument model-selection UX.
- Optional extras install backends without bloating core.
- HEC-HMS is used as a reference/adapter, not the universal runtime.
- Exact HMS-compatible kernels are implemented only where no trustworthy reusable implementation exists.
- Broad conceptual models are reused from established projects rather than cloned.
- SCE-UA is added now.
- DAD/DAR becomes a first-party meteorology module.
- Performance is designed around preparation, batching, caching, compiled hot loops, and parallel candidate evaluation rather than bolted on later.

That architecture gets the "one-stop shop" behavior without turning SparseHydro into an unmaintainable second HEC-HMS.

---

## 22. Key sources reviewed

### SparseHydro

- [SparseHydro 0.1.0a1 documentation](https://coc-msd.github.io/SparseHydro/)

### HEC-HMS official documentation

- [Available Loss Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/canopy-surface-infiltration-and-runoff-volume/infiltration/available-loss-methods)
- [Available Transform Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/transform/available-transform-methods)
- [Available Canopy Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/canopy-surface-infiltration-and-runoff-volume/canopy-interception/available-canopy-methods)
- [Surface Method selection](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/4.14/subbasin-elements/selecting-a-surface-method)
- [Baseflow applicability](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/baseflow/applicability-and-limitations-of-baseflow-models)
- [Available ET Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/evaporation-and-transpiration/available-evaporation-and-transpiration-methods)
- [Available Snow Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/available-snow-accumulation-and-melt-methods)
- [Energy Budget Snow Method](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/energy-budget-method)
- [Hybrid Snow Method](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/hybrid-snow-method)
- [Precipitation Available Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/meteorology/precipitation/precipitation-available-methods)
- [Available Channel Routing Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/channel-flow/available-channel-routing-methods)
- [Available Reservoir Routing and Storage Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/reservoir-modeling/available-reservoir-routing-and-storage-methods)
- [Optimization Search Methods](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/optimization/applicability-and-limitations-of-optimization-search-methods)
- [Running HEC-HMS with Jython](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsguides/basic-model-setup/hec-hms-project-management-improvements/running-hec-hms-with-jython)
- [HEC software terms](https://www.hec.usace.army.mil/SOFTWARE/terms_and_conditions.aspx)

### DAD / meteorology

- [HEC-MetVue Depth-Area-Duration](https://www.hec.usace.army.mil/confluence/metdoc/metum/3.2/processing-data/depth-area-duration)
- [HEC-MetVue DAD computations](https://www.hec.usace.army.mil/confluence/cwmsdocs/metum/3.3.0/depth-area-duration-computations-139731977.html)
- [HEC-HMS DAR tutorial](https://www.hec.usace.army.mil/confluence/hmsdocs/hmsguides/meteorologic-methods-in-hms/flow-frequency-simulation-options-in-hec-hms/creating-depth-area-reduction-curves-from-gridded-precipitation-data)

### Python packaging

- [PyPA: Writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- [PyPA: pyproject.toml specification](https://packaging.python.org/en/latest/specifications/pyproject-toml/)
- [PyPA: Creating and discovering plugins](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/)
- [Maturin](https://www.maturin.rs/)

### Solver implementations

- [SPOTPY on PyPI](https://pypi.org/project/spotpy/)
- [SPOTPY SCE-UA documentation](https://spotpy.readthedocs.io/en/latest/Algorithm_guide/)
- [`sceua` on PyPI](https://pypi.org/project/sceua/)

### Hydrologic backends and method libraries

- [EPA SWMM](https://www.epa.gov/water-research/storm-water-management-model-swmm)
- [swmm-toolkit](https://pypi.org/project/swmm-toolkit/)
- [PySWMM](https://pypi.org/project/pyswmm/)
- [pyet](https://pypi.org/project/pyet/)
- [hydrobricks](https://pypi.org/project/hydrobricks/)
- [hydrobricks model documentation](https://hydrobricks.readthedocs.io/en/latest/doc/models.html)
- [USGS pywatershed](https://pypi.org/project/pywatershed/)
- [Raven core](https://github.com/CSHS-CWRA/RavenHydroFramework)
- [RavenPy](https://pypi.org/project/ravenpy/)
- [SuperflexPy](https://pypi.org/project/superflexpy/)
- [HydPy](https://pypi.org/project/HydPy/)
- [jHECHMS](https://pypi.org/project/jhechms/)
- [NOAA-OWP repositories](https://github.com/orgs/NOAA-OWP/repositories)
- [NOAA-OWP Sac-SMA](https://github.com/NOAA-OWP/sac-sma)
- [NOAA-OWP Snow17](https://github.com/NOAA-OWP/snow17)
- [NOAA-OWP PET](https://github.com/NOAA-OWP/evapotranspiration)
- [Utah Energy Balance snow model](https://github.com/dtarb/UEB)

