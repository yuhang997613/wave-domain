# Wave-Domain Runtime & Bridges

[![CI](https://github.com/yuhang997613/wave-domain/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/wave-domain/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> One repository, one subproject — part of a [29-repository research portfolio](https://github.com/yuhang997613?tab=repositories).

Wave-domain data model and runtime (`wave_domain`), cross-subsystem bridge layer
(`weave_bridge`), string-theory simulation world (`string_world`), continuous
neural/quantum layer (`nn_continuum`), and branch/LSU RTL testbenches (`sim_brh`).

> One repository, five subprojects. Extracted from the WeaveSummer monorepo at
> source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`.
> Repo self-check: **`python verify.py` → PASS** (see [Verification](#verification)).

---

## What this is

This repository is the **wave-domain half** of WeaveSummer: the part that defines
what a "wave" *is* in the system (a complex field with amplitude and phase), how
waves move between otherwise incompatible subsystems, and the two large simulation
bodies that consume them — a string-theory world and a continuous
quantum/neural continuum.

Concretely it contains:

| Kind | Subproject | What it actually does |
|---|---|---|
| Runtime + data model | [`wave_domain/`](wave_domain/wave_domain/) | `ComplexWaveTensor` (Ψ = A·e^{iφ}), agent/world/sync/emergence loop, PCU emulation, RTL & quantum comm bridges, 20 pytest modules |
| Bridge layer | [`weave_bridge/`](weave_bridge/) | `WavePacket` + 8 operators + subsystem registry; 8 "weaving points" (WP-1…WP-8) that adapt external subsystems into the wave domain |
| Physics world | [`string_world/`](string_world/) | Calabi–Yau / M-theory / compactification / differential geometry / TDA / phenomenology modules, plus a large `examples/` experiment bench |
| Continuization layer | [`nn_continuum/`](nn_continuum/) | Bloch-sphere string continuization, phenomenological driving, pan-domain wave field, complex activation, kernel-OS, QTM dual interpretation, `nnqs` toolchain, complex wave-net scheduler; Python + Rust + SystemVerilog |
| RTL testbenches | [`sim_brh/`](sim_brh/) | Three Verilog testbenches for QIS v3.0 branch / BRH / LSU end-to-end behaviour |

393 provenance-tracked files, 4,275,206 bytes (≈4.1 MiB); 270 Python files
(269 tracked + `verify.py`) and 13 Verilog/SystemVerilog sources.

## Why

The monorepo's subsystems (string simulation, agent sync, neurocognitive stack,
hierarchical brain, papercrane, OS kernel, QSL compiler, protocol translator) each
had their own tensor type, their own clock, and their own notion of "state". Any
two of them could be wired together only by hand, and every new pairing produced
another bespoke adapter.

Two decisions fix that, and both live here:

1. **One data model, one invariant.** `ComplexWaveTensor` stores a field as
   amplitude `A` and phase `φ` and derives the complex tensor as `A·e^{iφ}`.
   Every operation — interference, Born-rule probability, Kuramoto phase coupling,
   quantum measurement — is expressible on those two real tensors.
2. **One wire format, many adapters.** `weave_bridge.WavePacket` is that wire
   format; the 8 operators (`encode`, `decode`, `propagate`, `synchronize`,
   `fuse`, `entropy`, `uncompute`, `embed`) are the whole protocol, and every
   subsystem is registered as an encode/decode pair. A subsystem that is *not*
   installed degrades to a structural fallback instead of crashing the pipeline.

The payoff is that a physics state, a quantum state, an embedding, and a
scheduler's urgency field are all *the same kind of object*, so they can be
synchronized, fused, and measured with the same four lines of code.

## Subprojects

| Subproject | Purpose | Key classes / functions | Entry points | Tests | Third-party deps |
|---|---|---|---|---|---|
| [`wave_domain`](wave_domain/wave_domain/) | Wave-domain runtime: tensor model, multi-agent loop, comm, sync, emergence, PCU, HDL, federated, perception, viz | `ComplexWaveTensor`, `TensorPool`, `WaveDomainConfig`, `WaveAgent`, `AgentWaveState`, `WaveDomainSystem`, `KuramotoModel`, `EmotionEmergenceEngine`, `PCUBatchExecutor`, `BridgeBase`, `E2EPipeline` | `python -c "import wave_domain"`; `WaveDomainSystem(cfg).run_simulation(n)` | `wave_domain/wave_domain/tests/` (20 modules, 406 collected) | **required** `numpy`, `torch`; optional `websockets`, `psutil`, `yaml`, `qiskit`, `cirq`, `pandas` |
| [`weave_bridge`](weave_bridge/) | Cross-subsystem unification: `WavePacket`, 8 operators, registry, 8 weaving points, WaveKPI | `WavePacket`, `encode`/`decode`/`propagate`/`synchronize`/`fuse`/`entropy`/`uncompute`/`embed`, `SubsystemRegistry`, `SharedKuramotoEngine`, `QuantumStateAsDistribution`, `CalabiYauWaveEmbedding`, `PapercraneBackedIntegrations`, `WaveKPI`, `QSLCProtoBridge` | `python -m weave_bridge {list,info,version,demo,bench,test}` | No test tree in this export (upstream `tests_weaving/` was not exported) | **required** `numpy`; optional `torch`, `papercrane`, `weave_summer_os`, `weave_proto`, `neurocognitive`, `hierarchical_brain_phase3`, `tvm` |
| [`string_world`](string_world/) | String-theory simulation world: geometry, topology, quantum, phenomenology, validation, visualization | `ComplexTensor`, `QuantumState`, `CalabiYauManifold`, `QuinticThreefold`, `HodgeDiamond`, `MTheory`, `KKTheory`, `ParticleSpectrum`, `PersistentHomology`, `QuantumNeuralPair`, `PhysicsValidator` | `python string_world/examples/basic_example.py`; `PYTHONPATH=string_world/src python -c "import calabi_yau"` | Script-style suites: `string_world/examples/test_*.py`, plus `src/phenomenology/test_phenomenology.py`, `src/projection/test_projection.py` | **required** `numpy`, `scipy`, `sympy`; optional `torch`, `matplotlib`, `scikit-learn`, `umap`, `emcee`, `cupy`, `mpi4py`, `requests`, `yaml` |
| [`nn_continuum`](nn_continuum/) | Continuous companion layer: Bloch-string continuization, phenomenological drives, pan-domain wave field, complex activation, kernel-OS, QTM dual interpretation, `nnqs` toolchain, complex wave-net scheduler | `BlochString`, `WaveNetPolicy`, `PCUVirtualEnv`, `QTM`, `Toolchain`, `KernelOS`, `AdaptivePixels`, `FieldCube`, `PICPUController`, `FieldPool` | `python nn_continuum/python/verify.py` (writes `verify_results.json` — run from a copy); `python nn_continuum/python/bloch_string.py` | `nn_continuum/python/verify.py` V1–V15 gates | **required** `numpy`; optional `scipy`, `torch` |
| [`sim_brh`](sim_brh/) | Verilog testbenches for QIS v3.0 branch / BRH / LSU | `tb_branch`, `tb_brh_e2e`, `tb_lsu_e2e` | `iverilog … && vvp …` (needs external `qis_rtl/`) | The three testbenches themselves | Icarus Verilog + the `qis_rtl/` tree (not exported here) |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data model and adapter
contracts, [docs/LAYOUT.md](docs/LAYOUT.md) for the file-by-file map, and
[docs/REVIEW.md](docs/REVIEW.md) for the defect list and test matrix.

## Quick start

No install step, no package metadata, no network. Python 3.10+ (`f-string`,
`from __future__ import annotations`, dataclasses). Tested on CPython 3.13.5.

```bash
git clone https://github.com/yuhang997613/wave-domain.git
cd wave-domain

# 1) Repository self-check — provenance hashes, Python compile, README links
python verify.py            # -> ok provenance / ok python-compile / ok readme-links / PASS

# 2) Import smoke (the four Python subprojects)
python - <<'PY'
import subprocess, sys
for path, mod in [("wave_domain", "wave_domain"), (".", "weave_bridge"),
                  ("nn_continuum/python", "wave_net"),
                  ("string_world/src", "calabi_yau")]:
    sys.path.insert(0, path)
    __import__(mod)
    print("ok", mod)
PY
```

Minimal runtime use — the data model and the bridge protocol, nothing optional:

```python
import sys; sys.path.insert(0, "wave_domain")        # inner package dir
import numpy as np
from wave_domain import ComplexWaveTensor, WaveDomainConfig

t = ComplexWaveTensor.from_numpy(np.array([1+0j, 0+1j, -1+0j, 0-1j]))
print(t.shape, t.device, t.norm, t.dtype)            # (4,) cpu 2.0 torch.float64
cfg = WaveDomainConfig()
print(cfg.n_agents, cfg.n_pcu, cfg.device, cfg.world_dt)  # 1000 10000 cpu 0.01
```

```python
from weave_bridge import embed, synchronize, fuse, entropy, propagate

wps  = [embed(f"wave {i}", dim=32) for i in range(4)]
sync = synchronize(wps, K=2.0, steps=50)
print(sync[0].metadata["order_parameter"])           # 1.0
print(entropy(fuse(sync)))                           # 3.075425
print(propagate(wps[0], 1.0).norm)                   # 1.0
```

Run the full multi-agent system (needs `torch`):

```python
import sys; sys.path.insert(0, "wave_domain")
from wave_domain import WaveDomainConfig
from wave_domain.system import WaveDomainSystem

cfg = WaveDomainConfig()
cfg.n_agents = 64
system = WaveDomainSystem(cfg)
result = system.run_simulation(n_steps=50)
print(result.global_summary)
```

CLI surface that works in this export:

```bash
python -m weave_bridge version     # WeaveBridge v1.0.0 (Full-Bridge-8-Subsystems)
python -m weave_bridge list        # numpy / papercrane / weave_summer_os / qslc
python -m weave_bridge info "hello wave"
```

The same three checks are wired into `make` (no `.ONESHELL`, no heredocs, so it
works with make 3.81+ anywhere):

```bash
make verify    # python verify.py
make smoke     # import all four Python subprojects
make demo      # tensor model + 8 operators, with assertions
make check     # verify + smoke + demo   (what CI runs)
make test      # wave_domain pytest suite (needs torch)
make clean     # drop __pycache__ / .pytest_cache
```

## Applications

- **Multi-agent wave runtime.** `WaveDomainSystem` runs an 8-phase step —
  world evolution → perception → batched cognition → communication → Kuramoto
  synchronization → emotion emergence → action → monitoring — over N agents
  (`apps/collaboration.py`, `apps/physics_simulation.py`).
- **Affective / social computing.** Emotion layers, empathy propagation, mood
  tracking, social-robot scenarios (`apps/affective_computing.py`,
  `apps/emotion_computing.py`, `emergence/emotion_emergence.py`).
- **Hardware prototyping.** Verilog/SystemVerilog generation, 256-PCU mesh,
  timing/power/resource estimation, FPGA project emission (`hdl/`), plus
  cycle-accurate RTL behaviour models in Python (`comm/rtl_*.py`,
  `comm/verilator_bridge.py`, `comm/qtx_simulator.py`, `comm/qproto_simulator.py`).
- **Quantum + wave interop.** State-vector simulation, wave↔quantum conversion,
  teleportation, error correction, Grover (`quantum/`), and quantum
  state → probability distribution bridging (`weave_bridge.quantum`).
- **Federal learning / large-scale deployment.** FedAvg/FedProx/FedNova/SCAFFOLD,
  Shamir secret sharing, differential privacy, sparse+paged memory for 10k agents
  (`federated/`, `pcu/`).
- **Physics research bench.** Calabi–Yau topology, flux compactification,
  M-theory dualities, holographic QCD, KK spectra, Bell-inequality and
  analytic-solution validation (`string_world/src`, `string_world/examples`).
- **Scheduler research.** Continuous complex-domain policy networks trained with
  CEM against a virtualised multi-domain PCU environment, with noise/safety/
  sampling-bound studies (`nn_continuum/python`).
- **Realtime observability.** WebSocket dashboard for agent states, emergence
  metrics and sync order parameters (`viz/`, needs `websockets`).

## Verification

`python verify.py` is the repository gate. It runs three checks and exits 0 only
if all pass:

| Check | What it proves |
|---|---|
| `provenance` | Every one of the 393 paths in `PROVENANCE.json` exists and its SHA-256 still matches the export hash (line endings normalised for text files) |
| `python-compile` | Every `.py` file compiles (isolated `py_compile`, output to a temp dir) |
| `readme-links` | Every relative link in this README resolves to an existing path |

Observed on this checkout:

```text
ok   provenance
ok   python-compile
ok   readme-links
PASS
[exit=0]
```

## Tests

| Suite | Command | Observed result |
|---|---|---|
| Repository gate | `python verify.py` | PASS, exit 0 |
| Import smoke (4 subprojects + namespace seam) | `make smoke` (see [Quick start](#quick-start)) | 13/13 imports OK, exit 0 |
| Core data-model + operator demo, with assertions | `make demo` | `DEMO OK`, exit 0 |
| `wave_domain` pytest | `python -m pytest wave_domain/wave_domain/tests -m "not slow"` | 406 collected → 377 passed, 10 failed, 9 skipped, 4 errors (2 defects + 1 environment cause — see [docs/REVIEW.md](docs/REVIEW.md)) |
| `wave_domain` quantum subset | `python -m pytest wave_domain/wave_domain/tests/test_quantum.py -q` | 10 passed, exit 0 |
| `nn_continuum` gates | `python nn_continuum/python/verify.py` | 11/15 PASS in this standalone export; the committed `verify_results.json` records 15/15 from the monorepo (V9/V12/V13/V15 need un-exported assets) |

Two cautions that the CI workflow is built around:

- **Do not run the full pytest suite from a writable checkout if you care about the
  tree.** `test_benchmarks.py::TestComparisonReport::test_export_default` calls
  `report.export_default(WAVE_DOMAIN_DIR / "benchmarks")`, which overwrites the
  tracked files `wave_domain/wave_domain/benchmarks/results/comparison_report.{json,md}`.
  Either run from a copy, or restore those two files afterwards.
- **`tmp_path` needs a writable base.** If `%TEMP%\pytest-of-<user>` is
  access-restricted, four `tmp_path` tests error with `PermissionError`; pass
  `--basetemp=<fresh dir>` to fix.

CI (`.github/workflows/ci.yml`) therefore runs only the two checks that are
guaranteed side-effect-free: `verify.py` and the import smoke, plus the
operator demo.

## Limitations

1. **Not a package.** There is no `pyproject.toml`/`setup.py`, and
   `wave_domain/wave_domain/` is a nested package directory. Imports only work
   with the right `sys.path` entry: `wave_domain/` for the runtime, repo root for
   `weave_bridge` and for `string_world.src.*`, `nn_continuum/python/` for the
   continuum modules, `string_world/src/` for its flat module names.
2. **The export is not self-contained for the monorepo-dependent paths.**
   `nn_continuum` V9 checks 20 sibling assets (`qis_rtl/`, `qslc/`, `docs/`,
   `qis_spec/`) and V12/V13/V15 need `nn_continuum/examples/wave_policy.nnqs`;
   neither exists here, so 4 of 15 gates cannot pass standalone.
3. **`weave_bridge` is a library, not a runnable demo, in this repo.**
   `python -m weave_bridge demo|bench|test` shell out to
   `examples/weaving_e2e.py`, `benchmarks/benchmark_p5.py` and `tests_weaving/`,
   none of which were exported. `version`, `list` and `info` work.
4. **`sim_brh` cannot be simulated here.** The testbenches `include "qis_pkg.vh"`
   and instantiate modules from `../qis_rtl/`, which is outside this repository.
5. **Optional subsystems are absent.** `papercrane`, `weave_summer_os`,
   `neurocognitive`, `agent_sync`, `hierarchical_brain_phase3`, `weave_proto`
   and `tvm` are not vendored; every adapter that needs them degrades to a
   fallback — and, in one case, does not (`ThousandCraneCoordinator`, see
   [docs/REVIEW.md](docs/REVIEW.md)).
6. **Two known defects fail 10 tests** in the default run: an unguarded optional
   import in `comm/thousand_crane_bridge.py` (8 failures) and
   `ComplexWaveTensor.__add__` rejecting Python `complex` scalars (2 failures).
7. **Heavy dependency surface.** `string_world/requirements.txt` lists GPU,
   MPI, TDA, plotting and quantum stacks; most `examples/` scripts need several
   optional libraries and are not part of any automated gate.
8. **RTL/HDL paths are generators, not silicon.** `hdl/` emits Verilog text and
   estimates resources/timing/power; those estimates are models, not measurements
   (`benchmarks/hardware_compare.py` says so explicitly).
9. **Some "benchmark" numbers are synthetic.** Baseline comparisons
   (`benchmarks/baselines.py`, `cuda_validator.py`) degrade to the NumPy baseline
   unless PyTorch/TensorFlow/JAX/CuPy are installed, and GPU results are skipped
   without a device.
10. **Docstrings are predominantly Chinese**; only this README and `docs/` are
    English. Tests are mixed pytest and script-style `main()` runners.

## Provenance

- Source: WeaveSummer monorepo, commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`.
- Export: `2026-11-25T00:48:21+0800`; 393 files; 4,275,206 bytes.
- Every file's source path, source hash and export hash is recorded in
  [`PROVENANCE.json`](PROVENANCE.json). That file is **read-only**: editing it
  invalidates `python verify.py`.
- The export intentionally drops assets that only exist in the monorepo
  (`qis_rtl/`, `qslc/`, `nn_continuum/examples/`, `weave_bridge/tests_weaving/`,
  `wave_domain/results/` inputs beyond the committed snapshots).

## License

MIT — see [LICENSE](LICENSE).
