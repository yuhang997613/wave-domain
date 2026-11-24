# Layout — Wave-Domain Runtime & Bridges

A file-by-file map of the export: what lives where, what is entry point, what is
data, and what is generated. 403 files outside `.git/`: 393 provenance-tracked
payload files plus 10 repository-level files (`.gitignore`, `.gitattributes`,
`LICENSE`, `Makefile`, `README.md`, `verify.py`, `PROVENANCE.json`,
`.github/workflows/ci.yml`, `docs/ARCHITECTURE.md`, `docs/REVIEW.md`).

---

## 1. Top level

```text
wave-domain/
├── README.md                     ← overview, quick start, subproject table, limitations
├── PROVENANCE.json               126 KiB — 393 file records (source path, source hash,
│                                 export hash, size). READ-ONLY: verify.py checks it.
├── verify.py                     ← the repository gate (stdlib only, no deps)
├── Makefile                      verify · smoke · test · clean targets
├── LICENSE                       MIT
├── .gitattributes .gitignore     line-ending + cache policy
├── .github/workflows/ci.yml      verify + import-smoke + demo jobs
├── docs/
│   ├── ARCHITECTURE.md           data model, adapters, test seams
│   ├── REVIEW.md                 findings D1–D4, E1–E4, F1–F6 + test matrix
│   └── LAYOUT.md                 this file
├── wave_domain/   115 files  1.5 MiB   runtime + data model (Python, torch)
├── weave_bridge/   26 files  162 KiB   wire format + adapters (Python, numpy)
├── string_world/  148 files  1.7 MiB   physics simulation (Python, numpy/scipy/sympy)
├── nn_continuum/  101 files  748 KiB   continuization layer (Python + Rust + Verilog)
└── sim_brh/         3 files   29 KiB   Verilog testbenches
```

Extension census (tracked payload): `.py` 269, `.md` 57, `.json` 27, `.v` 13,
`.rs` 8, `.mem` 7, `.yaml` 5, `.csv` 2, plus one each of `.html`, `.txt`, `.ini`,
`.bat`, `.ps1`, `.yml`, `.smv`, `.vh`, `.qis2`, `.toml`, `.gitattributes`.

---

## 2. `wave_domain/` — the runtime

```text
wave_domain/
├── pytest.ini                    single marker definition: slow
├── results/cross_paradigm/       4 files — committed benchmark snapshots (json+md)
└── wave_domain/                  ← the package (note the nesting)
    ├── __init__.py               exports ComplexWaveTensor, WaveDomainConfig; v0.1.0
    ├── system.py          366 L  WaveDomainSystem · SystemState · SimulationResult
    ├── core/
    │   ├── wave_tensor.py  605 L ComplexWaveTensor (Ψ = A·e^{iφ}) · TensorPool
    │   ├── config.py       255 L WaveDomainConfig + 9 nested config dataclasses
    │   └── unified_tensor.py 105 L TensorBridge (foreign tensor → wave)
    ├── agent/                     the cognition stack
    │   ├── wave_state.py   189 L AgentWaveState Ψ=(emotion, cognition, meta, phase, memory)
    │   ├── emotion_layer.py 362 L EmotionLayer · bidirectional · band activation · reconsolidation
    │   ├── cognition_layer.py 287 L AttentionGate · WorkingMemory · PredictiveCoding
    │   ├── meta_layer.py   137 L MetaCognitionLayer (decide / reflect / self-regulate)
    │   ├── cpbl.py         190 L central-peripheral bidirectional link (descending/ascending)
    │   └── wave_agent.py   275 L WaveAgent — composes all four layers
    ├── apps/                      runnable scenarios
    │   ├── collaboration.py 711 L grid world, Scout/Transporter/Builder roles
    │   ├── physics_simulation.py 860 L flocking · predator-prey · disaster · traffic
    │   ├── physical_sim.py 569 L string world · vibration modes · observer effect
    │   ├── affective_computing.py 663 L emotion recognition · regulation · empathy
    │   └── emotion_computing.py 618 L recognition · contagion · social robot
    ├── comm/                      13 files — the transport tier
    │   ├── wave_comm.py    387 L modulator · vacuum channel · entanglement · quality
    │   ├── fdm_router.py   234 L frequency-division multiplexing
    │   ├── rtl_bridge.py   323 L clock-accurate RTL port/bus model
    │   ├── qtx_simulator.py 535 L QTX controller + channel FSM + ECC
    │   ├── qproto_simulator.py 649 L 7-layer quantum protocol stack
    │   ├── rtl_wave_comm.py 398 L QTX+qproto+FDM composition
    │   ├── rtl_physics_bridge.py 783 L eMRAM v2 + NoC v2 bound to the physics world
    │   ├── verilator_bridge.py 1086 L Verilator harness + pure-Python fallback
    │   ├── papercrane_bridge.py 412 L · thousand_crane_bridge.py 304 L
    │   ├── neurocognitive_bridge.py 415 L · wave_tensor_bridge.py 458 L
    ├── sync/kuramoto.py    349 L classical · adaptive · hierarchical · distributed
    ├── emergence/emotion_emergence.py 1020 L 4-level emergence framework
    ├── evolution/           genetic · speciation · coevolution · neuroevolution (NEAT)
    ├── federated/           client · server (FedAvg/FedProx/FedNova/SCAFFOLD) · secure_agg · communication
    ├── hdl/                 verilog_gen 1307 L · pcu_mesh_gen 668 L · timing 500 L · fpga 392 L
    ├── integration/         bridges 570 L · e2e_pipeline 541 L · global_state 399 L · global_config 319 L
    ├── pcu/                 pcu_executor 577 L · sparse_memory 593 L · distributed_cluster 746 L · shared_batch_nn 184 L
    ├── perception/          vision · audio · text · tactile · fusion
    ├── physics/world_engine.py 315 L string-vibration world engine
    ├── quantum/             qcircuit 537 L · qbridge 583 L · qiskit_compat 228 L
    ├── scheduler/wave_scheduler.py 711 L Wave-MoE + CPBL + PCU allocation
    ├── benchmarks/          baselines 449 L · cuda_validator 341 L · hardware_compare 268 L
    │   └── results/         2 committed files: comparison_report.{json,md}
    ├── utils/               monitor 87 L · ASCII visualization 778 L
    ├── viz/                 ws_server 328 L · viz_bridge 186 L · static/dashboard.html
    └── tests/               21 files, 406 collected (20 test modules + __init__)
```

**Generated/cached:** `benchmarks/results/comparison_report.{json,md}` and
`results/cross_paradigm/*.json|md` are *committed snapshots*; re-running the
benchmark or `test_export_default` overwrites them (see REVIEW D4).

---

## 3. `weave_bridge/` — the wire format

```text
weave_bridge/
├── __init__.py            99 L   48 public names; imports numpy only
├── __main__.py            111 L   CLI: list · info · version · demo · bench · test
├── README.md                      upstream doc (claims v1.1.0; code is 1.0.0)
├── core/
│   ├── wave_packet.py     190 L   WavePacket dataclass + JSON/bytes round-trip
│   ├── operators.py       406 L   the 8 operators + fallbacks
│   └── registry.py        114 L   SubsystemRegistry (numpy registered by default)
├── sync/kuramoto_shared.py 194 L  WP-3 SharedKuramotoEngine
├── quantum/prob_native_bridge.py 204 L  WP-2 QuantumStateAsDistribution
├── calabi/cy_wave_embedding.py 145 L    WP-1 Calabi-Yau → wave
├── affect/emotion_to_sync.py 335 L      WP-4 emotion → coupling K
├── rhythm/brain_to_chrono.py 382 L      WP-5 neural rhythm → scheduler
├── compiler/bridge.py     606 L   WP-7 QSL compiler + weave_proto → packets
├── integrations/
│   ├── papercrane_native.py 268 L WP-8 six framework adapters
│   ├── papercrane_real.py 526 L   6 encoding strategies + explain_strategy
│   └── wos_real.py        73 L    real weave_summer_os Distribution bridge
└── benchmark/
    ├── wave_kpi.py        157 L   WaveKPI side-channel metrics
    └── cross_paradigm_compare.py 598 L  WP-6 cross-subsystem comparison
```

---

## 4. `string_world/` — the physics body

```text
string_world/
├── README.md  ·  requirements.txt (heavy: GPU/MPI/TDA/quantum/plotting)
├── configs/config.yaml           simulation · quantum · string · comm · TDA · chaos
├── spec/                         4 design documents (spec, checklist, tasks, summary)
├── src/                          ← library (16 importable packages)
│   ├── core/            ComplexTensor · QuantumState · DensityMatrix · MeasurementResult
│   ├── calabi_yau/      manifold · quintic · topology (Hodge, Chern) · mirror symmetry
│   ├── compactification/ ricci_flat · moduli_space · stability · flux_compactification
│   ├── dimensional_reduction/ kk_theory · effective_action · particle_spectrum
│   ├── differential_geometry/ tensors · forms · covariant_derivative
│   ├── projection/      coordinate_transform · induced_geometry · projection
│   ├── m_theory/        superalgebra · supergravity · brane · duality · m_theory
│   ├── phenomenology/   particle_physics · cosmology · experimental_predictions ·
│   │                    analytic_derivations · bundle_construction · duality_aware_tda
│   ├── quantum/         operators (Schrodinger, entanglement) · quantum_neural_pair
│   │                    quantum_core.py — 0 bytes (see REVIEW F1)
│   ├── string_vib/      vibration modes · probability cloud
│   ├── tda/             persistent homology (reference + optimised)
│   ├── chaos/           dynamic equilibrium · state monitor · adaptive control
│   ├── comm/            light pulses · vacuum channel · quantum modulation
│   ├── validation/      physics_validation · entangled_state (Bell test)
│   ├── visualization/   wavefunction · vibration · quantum state · Bell
│   └── integration/     system integrator · unified interface · performance optimiser
├── examples/                     54 files — demos, experiments, script-style tests
│   ├── basic_example.py          the one safe entry point (numpy only)
│   ├── test_*.py                 12 script suites (calabi_yau, m_theory, projection, …)
│   ├── advanced_physics_platform.py · qcd_holographic_experiments.py · cpc_2027_experiments.py
│   ├── gpu_* · mpi_* · quantum_* · bayesian_analysis.py · symbolic_computing_interface.py
│   ├── workflow_*                automation · persistence · parallel execution · templates
│   ├── data_cache/               cached PDG dataset (committed)
│   └── output/cpc_2027/          2 committed result snapshots
└── tools/analyze_dependencies.py  ASCII dependency-graph generator
```

Two import styles exist (see ARCHITECTURE §4.4): namespace form
`from string_world.src.core.data_structures import ComplexTensor` (repo root on
`sys.path`, used by `wave_domain`), and flat form `import calabi_yau`
(`string_world/src` on `sys.path`, used by `examples/`).

---

## 5. `nn_continuum/` — the continuization layer

```text
nn_continuum/
├── README.md                     13 KiB project overview
├── verify_results.json           15 gate records (committed, upstream run)
├── run_verify.ps1                driver: Rust build + Python V1–V15
├── docs/                         16 design docs (ARCHITECTURE, MAPPING, GRAMMAR,
│                                 SELF_REFERENCE, RESEARCH_P0–P3/T2/T4, PAPER_DRAFT,
│                                 TECH_REPORT, WAVE_NN_SCHEDULER, ROADMAP, PROPOSAL)
├── python/                       ← 34 files, the numpy reference implementation
│   ├── verify.py          237 L  V1–V15 gates; writes ../verify_results.json
│   ├── bloch_string.py    195 L  gates → geodesic string on the Bloch sphere
│   ├── phenomenology.py   158 L  DriveSpec (rabi/flux/photonic/tunnel) + RK4 evolve
│   ├── wavefield.py       130 L  FieldCube Ψ[D, Ny, Nx] over 6 domains
│   ├── complex_act.py     130 L  modrelu/crelu/zrelu/amp_gate + AdaptivePixels
│   ├── kernel_os.py       209 L  streaming job scheduler with PI gain control
│   ├── qtm_dual.py        254 L  discrete/continuous dual interpretation + Q1.7
│   ├── toolchain.py       513 L  nnqs lexer/parser + QSL/QIS dual backend
│   ├── selfref.py         112 L  self-reference fixed point + acyclic check
│   ├── weave_check.py      69 L  read-only check of 20 external assets
│   ├── wave_net.py        157 L  WaveNetPolicy (complex params, nnqs-declared layers)
│   ├── t2_wavenet_v2.py   194 L  decorrelated readout variants
│   ├── pcu_virtual_env.py 450 L  PCUVirtualEnv + make_battery + profiles
│   ├── pcu_env_v2.py      309 L  DAG dependencies + preemption
│   ├── train_wave_scheduler.py 319 L  CEM training (writes weights/)
│   ├── train_par.py       156 L  process-parallel CEM (bit-identical)
│   ├── p1_rl.py 547 L · p1_temporal.py 184 L · p1_compare.py 92 L
│   ├── p0_common 254 L · p0_stats 204 L · p0_ablation 368 L · p0_baselines 225 L
│   │   · p0_primitives_seeds 192 L
│   ├── p2_cosim.py 168 L · p2_noise.py 145 L
│   ├── p3_bounds.py 134 L · p3_safety.py 335 L · p3m_chord_check 75 L · p3m_q17_check 62 L
│   ├── t2_exp.py 288 L · t4_inner.py 309 L · ucmw.py 200 L · _e2.py 11 L
│   ├── weights/                 14 committed .json/.npz-named snapshots
│   ├── p2_out/                  5 committed artifacts (trace, replay, noise report)
│   └── t4_out/                  6 committed .mem dumps
├── rust/                         Cargo.toml + 8 src files (bloch/field/kernel/phenom/qtm/dsl)
│                                 + rust_out.json (cross-language reference output)
├── rtl/                          11 files: cn_wave_accel(.12).v · cn_qtm_sched.v ·
│                                 cn_gate_lane.v · cn_cont_lane.v · cn_pkg.vh · 5 testbenches
└── p3_smv/p3_qtm_sched.smv       model-checkable scheduler
```

`python/weights/` and `python/p*_out/` hold **committed experiment outputs**; the
`p*`/`t*` harnesses overwrite them when re-run (REVIEW §7 rule 3).

---

## 6. `sim_brh/` — RTL testbenches

```text
sim_brh/
├── tb_branch.v      13 KiB   BEQ / BNE / JMP / JAL
├── tb_brh_e2e.v      9 KiB   end-to-end branch replay vs Python (RTL cross-check)
└── tb_lsu_e2e.v      7 KiB   LD / ST end-to-end
```

Each begins with a compile/run recipe against `../qis_rtl/` and a literal expected
PC/register trace. That directory is not in this export, so the files document the
contract and cannot be simulated here (REVIEW E3).

---

## 7. Entry points

| Purpose | Command | Needs |
|---|---|---|
| Repository gate | `python verify.py` | stdlib only |
| Import smoke | see README Quick start | numpy (+torch for `wave_domain`) |
| Bridge CLI (working verbs) | `python -m weave_bridge version\|list\|info` | numpy |
| Bridge CLI (needs monorepo assets) | `python -m weave_bridge demo\|bench\|test` | `examples/`, `benchmarks/`, `tests_weaving/` — absent |
| Build a system | `from wave_domain.system import WaveDomainSystem` | torch |
| Physics demo | `python string_world/examples/basic_example.py` | numpy |
| Continuum gates | `python nn_continuum/python/verify.py` (from a copy) | numpy, scipy |
| Hardware gen | `python -c "from wave_domain.hdl import verilog_gen"` | stdlib |
| Dashboard | `wave_domain.viz.WaveVizServer` | `websockets` |

`sys.path` recipes (there is no installed package):

| Import | `sys.path` entry |
|---|---|
| `wave_domain.*` | `<repo>/wave_domain` |
| `weave_bridge.*` | `<repo>` |
| `string_world.src.*` | `<repo>` (namespace package) |
| `calabi_yau`, `core`, `quantum`, … | `<repo>/string_world/src` |
| `wave_net`, `bloch_string`, `verify`, … | `<repo>/nn_continuum/python` |

---

## 8. Conventions

- **Docstrings are Chinese** in `wave_domain` and `string_world`; `nn_continuum` and
  `weave_bridge` mix Chinese and English. Repository-level docs (this file,
  `README.md`, `ARCHITECTURE.md`, `REVIEW.md`) are English.
- **Tests** live in `wave_domain/wave_domain/tests/` (pytest, one `slow` marker).
  `string_world` uses script-style `main()` suites that pytest does not collect;
  `nn_continuum` uses its own `verify.py` harness; `sim_brh` uses Verilog
  testbenches. There is no unified test runner.
- **Naming**: `test_*` for pytest files; `p0_/p1_/p2_/p3_/t2_/t4_` prefixes in
  `nn_continuum` are research tracks, not package structure.
- **Data files** are committed deliberately (weights, traces, reports). Treat
  `PROVENANCE.json`, `nn_continuum/verify_results.json`, `nn_continuum/python/weights/`,
  `nn_continuum/python/{p2_out,t4_out}/`, `wave_domain/{results,benchmarks/results}/`
  and `string_world/examples/{data_cache,output}/` as read-only.
- **No packaging metadata**: no `pyproject.toml`, no `setup.py`. Do not add one that
  claims to install the subprojects without restructuring the nested
  `wave_domain/wave_domain/` layout first.
- **Generated files**: `__pycache__/`, `*.py[cod]`, `.pytest_cache/` are gitignored;
  none are committed.
