# Architecture — Wave-Domain Runtime & Bridges

Scope: how wave data is represented, how it crosses subsystem boundaries, what the
two simulation bodies (`string_world`, `nn_continuum`) contribute, and where the
test seams are. File-level detail lives in [LAYOUT.md](LAYOUT.md); defects and
measured behaviour in [REVIEW.md](REVIEW.md).

---

## 1. Layering

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  consumers: apps/ · emergence/ · viz/ · benchmarks/            (wave_domain)  │
├──────────────────────────────────────────────────────────────────────────────┤
│  runtime:  WaveDomainSystem.run_step()  — 8-phase multi-agent loop           │
│            agent/ (emotion · cognition · meta · CPBL)  scheduler/            │
├──────────────────────────────────────────────────────────────────────────────┤
│  transport: comm/  (wave_comm · FDM router · RTL/QTX/QPROTO sims · verilator)│
│             sync/  (Kuramoto family)        integration/ (bridges · pipeline)│
├──────────────────────────────────────────────────────────────────────────────┤
│  DATA MODEL:  core/wave_tensor.py  ComplexWaveTensor  Ψ = A·e^{iφ}           │
│               core/config.py       WaveDomainConfig                          │
├──────────────────────────────────────────────────────────────────────────────┤
│  WIRE FORMAT: weave_bridge.WavePacket + 8 operators + SubsystemRegistry      │
├──────────────────────────────────────────────────────────────────────────────┤
│  leaf simulations:  string_world/  (physics)   nn_continuum/ (continuization)│
│                     sim_brh/       (RTL testbenches)                         │
└──────────────────────────────────────────────────────────────────────────────┘
```

Two independent axes matter:

- **Vertical**: amplitude/phase data model → runtime → transport → consumers.
  Everything above `core/` speaks `ComplexWaveTensor`; nothing above it invents a
  second tensor type.
- **Horizontal**: `weave_bridge` is the *inter-repository* axis. Its `WavePacket`
  is deliberately **not** `ComplexWaveTensor` — it is a NumPy complex vector plus
  provenance metadata, so adapting a subsystem does not drag `torch` into it.

That split (torch-based runtime model vs NumPy-based wire type) is the single most
important architectural fact in this repository, and it is why `wave_domain`
requires `torch` while `weave_bridge` requires only `numpy`.

---

## 2. The wave data model

### 2.1 `ComplexWaveTensor` — the invariant

`wave_domain/wave_domain/core/wave_tensor.py:20`

```python
@dataclass
class ComplexWaveTensor:
    amplitude: torch.Tensor   # A ≥ 0
    phase:     torch.Tensor   # φ ∈ ℝ
```

The complex field is *derived*, never stored:

| Member | Definition | Use |
|---|---|---|
| `complex_data` (property) | `torch.complex(A·cos φ, A·sin φ)` | any complex algebra, serialisation |
| `intensity` (property) | `A ** 2` | Born-rule probability density |
| `norm` (property, float) | `sqrt(Σ A²)` | normalisation check |
| `entropy()` | Shannon entropy of `intensity`, normalised | information measures |

Why store amplitude and phase separately rather than a complex tensor?

1. `A ≥ 0` and `φ ∈ ℝ` are the quantities the physics actually constrains; keeping
   them explicit lets `__post_init__` enforce `A ≥ 0`, matching shapes, and a single
   device (`wave_tensor.py:35`) — invariants a raw complex tensor cannot express.
2. Phase-only operations (Kuramoto coupling, phase locking, interference) become
   cheap real-tensor ops with no complex arithmetic.
3. Interference and coherence are then *ratios of real tensors* rather than
   arguments into `torch.angle`, which keeps gradients well-defined.

Constructors (`wave_tensor.py:80–190`): `from_complex(torch.Tensor)`,
`from_numpy(np.ndarray)`, `from_torch(torch.Tensor)`, `random(shape)`,
`zeros`, `ones`, `plane_wave(shape, k)`, `from_pool` / `release_to_pool`.

Operations (`wave_tensor.py:204–500`): `__add__` (interference), `__sub__`,
`__mul__` / `__truediv__` (scalar or broadcast tensor), `normalize`,
`interference_with`, `phase_difference`, `coherence`, `apply_phase_shift`,
`apply_amplitude_mask`, `extract_slice`, `concatenate`, `to(device)`, `half`,
`float`, `batch_stack` / `from_batch`, `detach`, `clone`.

`TensorPool` (`wave_tensor.py:538`) caches `(shape, device, dtype)` keys and hands
out reusable buffers; `stats()` reports hit/miss counters. This exists because the
runtime allocates tensors per agent per step.

> **Known defect.** `from_complex` calls `data.is_complex()`, which only exists on
> `torch.Tensor`; the docstring promises NumPy compatibility. Pass NumPy input to
> `from_numpy`. And `__add__` accepts only `ComplexWaveTensor` or `int`/`float` —
> a Python `complex` raises `TypeError` (`wave_tensor.py:217`). Both are recorded
> in [REVIEW.md](REVIEW.md).

### 2.2 `WaveDomainConfig` — one config tree

`wave_domain/wave_domain/core/config.py:255`. Nested dataclasses, one per concern:
`ELNNConfig`, `CognitionConfig`, `MetaCognitionConfig`, `AgentConfig`,
`WorldConfig`, `CommConfig`, `SyncConfig`, `EmergenceConfig`, `SchedulerConfig`,
all hung off `WaveDomainConfig` (`n_agents`, `n_pcu`, `device`, `dtype`,
`world_dt`, `n_steps`, `save_interval`, `enable_*` flags).

Defaults are production-shaped, not test-shaped: `n_agents=1000`,
`n_pcu=10000`, `device="cpu"`, `world_dt=0.01`. Tests override by constructing a
fresh config — there is no global singleton here, which is why the pytest suite can
run modules in one process.

### 2.3 Agent state → system state

```text
AgentWaveState   Ψ_agent = (Ψ_emotion, Ψ_cognition, Ψ_meta, Ψ_phase, Ψ_memory)
      │            wave_domain/agent/wave_state.py:1
      ▼
EmotionLayer  ·  CognitionLayer  ·  MetaCognitionLayer  ·  BidirectionalLink (CPBL)
      │            agent/emotion_layer.py · cognition_layer.py · meta_layer.py · cpbl.py
      ▼
WaveAgent                                          agent/wave_agent.py:1
      │
      ▼
SystemState(step, world, agent_states, sync_metrics, emergence_metrics, …)
SimulationResult(states, global_summary, …)         system.py:34–57
```

`WaveDomainSystem` (`system.py:58`) owns `agents: Dict[int, WaveAgent]`,
`physical_world`, `sync_model`, `emergence_engine`, and optional comm/scheduler
components. `run_step()` (`system.py:165`) executes a fixed 8-phase order:

| # | Phase | Code path |
|---|---|---|
| 1 | world evolution | `physical_world.evolve(dt=cfg.world_dt)` |
| 2 | per-agent perception | `physical_world.perceive(pos, Ψ)` → `agent.receive_perception` |
| 3 | batched cognition | shared-NN batch forward over stacked `perception.to_complex().real` |
| 4 | communication | `_process_communication()` via `WaveCommManager` / FDM router |
| 5 | Kuramoto sync | `sync_model.sync(phases)` |
| 6 | emotion emergence | `EmotionEmergenceEngine.step()` |
| 7 | action execution | batched per-agent action |
| 8 | monitoring | `GlobalMonitor` + `SystemState` assembly |

Because phase 3 stacks all agents into one batch, the loop cost is dominated by
`n_agents` memory, not by Python iteration — this is what `pcu/` and
`tests/test_scale_10k.py` exist to examine.

### 2.4 Synchronization family

`wave_domain/wave_domain/sync/kuramoto.py`:

| Class | Model |
|---|---|
| `KuramotoModel` | classical `dθᵢ/dt = ωᵢ + (K/N)·Σⱼ sin(θⱼ − θᵢ)`, returns `SyncResult(phases, order_param, …)` |
| `AdaptiveKuramoto` | coupling adapts to instantaneous order parameter |
| `HierarchicalKuramoto` | intra-cluster K plus inter-cluster K, built from a two-level adjacency matrix |
| `DistributedKuramotoSynchronizer` | windowed/streaming variant for 10k+ agents, driven by `SyncConfig` |

`order_parameter` is `|⟨e^{iθ}⟩|`; the same statistic surfaces in
`weave_bridge.sync.SharedKuramotoEngine` and in the viz stream, so a synced system
reads the same number everywhere.

### 2.5 PCU / QIS emulation

`pcu/pcu_executor.py` models the hardware contract: `PCUState` = 4 CU + eMRAM + NoC
port; `QISInstructionSet` enumerates the wave-instruction family (`WCONV 0x00`,
`WATT 0x01`, `WPOOL 0x02`, `WMIX 0x03`, `MRT 0x0C`, …); `PCUEmulator` executes one
PCU; `PCUBatchExecutor` runs `N` PCUs × 4 CUs as a batch. `shared_batch_nn.py`
collapses `N` per-agent networks into one shared network to remove the `O(N)`
Python loop; `sparse_memory.py` (`SparseTensor`, `PagedMemory`, `SlabAllocator`)
keeps 10k-agent state inside a memory budget.

`hdl/` generates Verilog *text* for the same primitives (`verilog_gen.py`,
`pcu_mesh_gen.py`, `timing_optimizer.py`, `fpga_prototype.py`). It is a code
generator plus analytic estimates — not a synthesis flow.

---

## 3. Bridge adapters

There are three distinct adapter families. Confusing them is the main source of
misreading this repository.

### 3.1 `weave_bridge.WavePacket` — the wire format

`weave_bridge/core/wave_packet.py:24`

```python
@dataclass
class WavePacket:
    psi: np.ndarray              # complex128 vector, forced in __post_init__
    origin: str = "unknown"      # producing subsystem
    domain: str = "generic"      # physical domain
    frequency: float = 0.0       # ω
    phase: float = 0.0           # θ
    amplitude: float = 1.0       # A
    entropy: float = 0.0         # S
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
```

Derived: `norm` (L2), `probability` (Born rule `|ψ|²`), `is_normalized`,
`normalize()`, plus JSON/dict/bytes round-trip helpers. `__post_init__` coerces any
non-complex input to `complex128`, so a packet is always a legal wave function.

### 3.2 The eight operators — the whole protocol

`weave_bridge/core/operators.py` (exported at package root):

| Operator | Signature | Semantics / invariant |
|---|---|---|
| `encode` | `(obj, target) -> WavePacket` | dispatch on type + registry lookup, falls back to `_encode_fallback` |
| `decode` | `(wp, target) -> obj` | inverse of `encode`, registry-driven |
| `propagate` | `(wp, t, H=None) -> WavePacket` | free evolution `e^{-iHt}` (or phase advance `ω·t`); norm preserved |
| `synchronize` | `(wps, K, steps) -> List[WavePacket]` | Kuramoto coupling on packet phases; writes `metadata["order_parameter"]` |
| `fuse` | `(wps, method) -> WavePacket` | probability fusion (`geometric_mean` by default), renormalised |
| `entropy` | `(wp) -> float` | Shannon entropy of `probability` |
| `uncompute` | `(wp) -> WavePacket` | Bennett-style reversible step (phase conjugation/inverse rotation) |
| `embed` | `(input, dim) -> WavePacket` | modality → wave (`_embed_string` hashing, `_embed_array` projection) |

`WaveOperatorError` is raised for unsupported types rather than returning a silent
empty packet — except inside `encode`'s fallback, which deliberately degrades.

### 3.3 `SubsystemRegistry` — the extension seam

`weave_bridge/core/registry.py:1`. `register_subsystem(name, encode_fn, decode_fn,
native_type=None, version)` returns a `SubsystemEntry`; `registry.list()` / `.get()`
back the CLI's `list` command. Only `numpy` is registered unconditionally
(`registry.py:114`); `papercrane`, `weave_summer_os` and `qslc` register at import
time from their own modules when available, which is why `python -m weave_bridge list`
prints four entries even without those packages installed — registration is
nominal, availability is separate (`is_*_available()` helpers).

### 3.4 The weaving points WP-1 … WP-8

Each WP is one adapter with a single responsibility, and each external dependency
is optional:

| WP | Module | Adapts | Fallback when the dependency is missing |
|---|---|---|---|
| WP-1 | `calabi/cy_wave_embedding.py` | `string_world` Calabi–Yau state → `papercrane.WaveEmbedding` | embed into a wave packet directly |
| WP-2 | `quantum/prob_native_bridge.py` | quantum wave function → `weave_summer_os.qsl` `Distribution` (closed-form expectation/variance/entropy/quantiles) | local closed-form implementation |
| WP-3 | `sync/kuramoto_shared.py` | unifies `agent_sync` and `papercrane.meta_crane` Kuramoto into one engine | own vectorised implementation |
| WP-4 | `affect/emotion_to_sync.py` | `neurocognitive` ELNN emotion → Kuramoto coupling `K` | neutral coupling profile |
| WP-5 | `rhythm/brain_to_chrono.py` | `hierarchical_brain_phase3` rhythms → `chrono_scheduler` | fixed period schedule |
| WP-6 | `benchmark/cross_paradigm_compare.py` | runs one workload across subsystems, scored by `WaveKPI` | NumPy adapter only |
| WP-7 | `compiler/bridge.py` | QSL compiler + `weave_proto` translator → wave packets | `_BuiltinProtoTranslator` |
| WP-8 | `integrations/papercrane_native.py` | 6 framework adapters (PyTorch/LangChain/TorchFX/TVM/asyncio/Thermo) behind `PapercraneBackedIntegrations` | per-bridge no-op |

`integrations/papercrane_real.py` is the interesting one: it selects among six
encoding strategies by priority — `agentic` → `trained` (SVD of `emb._matrix`) →
`memorized` → `layerwise` (GRU/layer weights) → `predictive` → `structural`
(architecture fingerprint, always solvable). `explain_strategy(crane)` exposes the
decision, so a fresh, untrained model still yields a meaningful 16-dim wave
instead of a zero vector.

`benchmark/wave_kpi.py` (`WaveKPI`) is a *side channel*: `measure(wp,
subsystem=…, latency_ms=…)` records latency/throughput/energy/entropy without
mutating the packet.

### 3.5 `wave_domain.integration.bridges` — the framework adapters

Different problem, different contract. `integration/bridges.py:102` defines
`BridgeBase`, and every bridge implements exactly three things:

```python
_load_module()                # resolve the foreign package, lazily
_translate_to_framework(p)    # wave_domain → foreign
_translate_from_framework(p)  # foreign → wave_domain
```

wrapped by a resilience shell:

| Component | Responsibility |
|---|---|
| `BridgeStatus` (`bridges.py:46`) | `UNINITIALIZED / OK / DEGRADED / FAILED` |
| `BridgeCircuitBreaker` (`:55`) | `call(fn)` with failure counting, open/half-open/reset |
| `_record_event` (`:214`) | bounded event log per direction |
| `_handle_failure` (`:226`) | degrade instead of raise; instance survives |
| `health()` (`:191`) | structured status for monitoring |

Concrete subclasses: `StringWorldBridge`, `AgentSyncBridge`,
`NeurocognitiveBridge`, `HierarchicalBrainBridge` (`bridges.py:242`+). A missing
foreign module yields `BridgeStatus.DEGRADED`, not an exception — the contract the
robustness tests in `tests/test_integration_robust.py` enforce.

`integration/e2e_pipeline.py` composes bridges into `E2EPipeline`: `PipelineStage`
(input/output spec + transform + error policy), `Backpressure`
(`BackpressureMode`), `CircuitBreaker`, `HealthCheck`, `MetricsCollector`
(`StageMetrics`). `integration/global_config.py` adds a dot-path config
(`config.get("wave.n_agents")`) with YAML/JSON load-save and inheritance;
`integration/global_state.py` adds versioned shared state with pub/sub
(`StateVersion`, `StateDelta`, `StateSubscriber`, `SyncBarrier`).

### 3.6 Communication adapters

`wave_domain/wave_domain/comm/` is a second adapter tier, aimed at hardware:

| Module | Role |
|---|---|
| `wave_comm.py` | `QuantumModulator`, `VacuumChannel`, `EntanglementManager`, `CommQualityMonitor`, `WaveCommManager` — logical wave comms |
| `fdm_router.py` | frequency-division multiplexing: one channel per agent pair, interference isolation |
| `rtl_bridge.py` | `RTLPortSimulator` (clock-phase port timing), `Signal`/`Register`/`Wire`, `RTLBusBridge` (pack/unpack + CRC) |
| `qtx_simulator.py` | behaviour model of the QTX controller: arbitration, load balancing, protocol selection, ECC, channel FSM with timeout/auto-recovery |
| `qproto_simulator.py` | 7-layer quantum protocol stack (L1/L2 … L7 application), session/transport/network layers |
| `rtl_wave_comm.py` | composes QTX + qproto + FDM into `WaveDomainRTLComm` |
| `rtl_physics_bridge.py` | eMRAM v2 region map + NoC v2 XY routing bound to the physics world |
| `verilator_bridge.py` | Verilator-style harness with a pure-Python cycle-accurate fallback |
| `papercrane_bridge.py`, `thousand_crane_bridge.py`, `neurocognitive_bridge.py`, `wave_tensor_bridge.py` | subsystem-specific adapters (see §3.4 caveat) |

`comm/wave_tensor_bridge.py` is the canonical cross-subproject ingress: it imports
`string_world.src.core.data_structures.ComplexTensor` and converts it into
`ComplexWaveTensor`. This works because `string_world/` is importable as a PEP 420
namespace package when the repository root is on `sys.path` — see §5.4.

---

## 4. `string_world` — the physics body

### 4.1 Shape

Two trees: `src/` (16 packages, importable) and `examples/` (33 scripts — demos,
experiments, and script-style test suites). `src/` is the library; `examples/`
is a research bench and is not covered by any automated gate.

### 4.2 Layer order

```text
geometry / topology     calabi_yau/  differential_geometry/  projection/
        │
        ▼
compactification        compactification/  dimensional_reduction/
        │
        ▼
unified theory          m_theory/  (superalgebra · supergravity · brane · duality)
        │
        ▼
observables             phenomenology/  (particle_physics · cosmology ·
                        experimental_predictions · analytic_derivations ·
                        bundle_construction · duality_aware_tda)
        │
        ▼
dynamics                quantum/ (operators · quantum_neural_pair)  string_vib/
                        tda/  chaos/  comm/
        │
        ▼
validation              validation/ (physics_validation · entangled_state)
                        visualization/
```

### 4.3 Core types

`src/core/data_structures.py`: `ComplexTensor` (the type `wave_domain` ingests),
`QuantumState`, `DensityMatrix`, `MeasurementResult`. These are NumPy-based and
have no dependency on `torch`, which is what makes the `wave_domain` bridge one-way
and cheap.

Notable algorithmic content: `topology.py` (Hodge diamonds, Euler characteristic,
Chern classes), `quintic_threefold.py`, `mirror_symmetry.py`; `m_theory/` (SUSY
algebra, 11D SUGRA, M2/M5 branes, S/T/U duality network); `phenomenology/`
(analytic Higgs/inflation closed forms, monad bundle construction with slope
stability, Yukawa matrices); `tda/topological_analysis*.py` (persistent homology,
two implementations — reference and optimised); `validation/physics_validation.py`
(analytic-solution comparison, Bell inequality, string energy quantisation).

### 4.4 The namespace seam

There is no `string_world/__init__.py`, and module names inside `src/` are flat and
generic (`core`, `quantum`, `tda`, `comm`). Two import styles coexist, and they are
**not interchangeable**:

```python
# A. cross-repository style, repo root on sys.path  (used by wave_domain)
from string_world.src.core.data_structures import ComplexTensor      # works via PEP 420

# B. flat style, string_world/src on sys.path      (used by examples/)
from core.data_structures import ComplexTensor
import calabi_yau
```

Style B leaks generic names (`core`, `quantum`) into `sys.path`, so it must be used
in isolation. Style A is the one to prefer when integrating.

---

## 5. `nn_continuum` — the continuization body

### 5.1 The chain

```text
discrete gate list
   │ bloch_string.BlochString        string on the Bloch sphere; geodesic segments
   ▼
continuous trajectory  ──►  phenomenology.DriveSpec / evolve (RK4)
   │                          rabi · flux_sweep · photonic · tunnel drives
   ▼
pan-domain wave field        wavefield.FieldCube  Ψ[D, Ny, Nx], D ∈ {E,T,M,P,Th,Q}
   │
   ▼
complex activation           complex_act: modrelu/crelu/zrelu/amp_gate + AdaptivePixels
   │
   ▼
kernel-OS scheduling         kernel_os.KernelOS: stream jobs, PI-controlled gain
   │
   ├──► qtm_dual.QTM         discrete/continuous dual interpretation, Q1.7 fixed point
   └──► toolchain.Toolchain  nnqs lexer/parser + QSL/QIS dual backend
```

Each stage is independently verifiable, which is exactly what the `verify.py`
gates V1–V8 check (fidelity of round-trip, Rabi π-pulse population, energy
conservation, activation gain, zero missed deadlines, dual-interpreter agreement,
instruction emission, self-reference fixed point).

### 5.2 Complex wave-net policy and CEM

`python/wave_net.py`: `WaveNetPolicy` is a complex-parameter network whose *layer
program* is declared by an `nnqs` program. Operators map 1:1 onto QIS wave
instructions: `wconv→WCONV 0x10`, `watt→WATT 0x14`, `wpool→WPOOL 0x18`,
`wnorm→WNORM 0x1C`, `act→` quantised CU, `readout→MRT 0x24`. Output is a per-domain
urgency `u_d`, turned into a multiplier `1 + softplus(u_d)` handed to the scheduler.
Parameters are complex; training is evolutionary (CEM) over the flattened
real/imag vector — no autograd, which keeps the policy portable to the RTL
implementation. `train_par.py` is the same deterministic algorithm with process
parallelism, asserted bit-identical to the serial version.

### 5.3 Virtual PCU environment

`python/pcu_virtual_env.py`: `PCUVirtualEnv` models `n` shared PCUs with per-domain
profiles (`compute_burst`, `quantum_io`, `thermal_wave`, `photonic_stream`,
`mixed`, `stress_variance`), a 7-feature state field, and a `deep=True` mode that
expands to 12 features (the "F=12 deep state field"). `pcu_env_v2.py` adds job
dependency DAGs and preemption. A policy is scored by missed deadlines and reward;
the gates assert zero misses on the standard profiles, with `stress_variance`
intentionally harder.

### 5.4 QTM dual interpretation

`python/qtm_dual.py`: the same gate sequence has a **discrete** interpretation
(`DiscreteInterp`, exact 2×2 matrices) and a **continuous** one (`ContInterp`,
rotation angles on the sphere). They are decoupled — neither is derived from the
other — and reconciled only at measurement. Q1.7 fixed-point utilities
(`to_q17`, `from_q17`, `q17_mul`, `q17_matvec`) model the hardware datapath, so the
numeric gap between float and Q1.7 is measurable rather than assumed.

### 5.5 Three implementations, one behaviour

| Implementation | Location | Role |
|---|---|---|
| Python | `nn_continuum/python/` | reference semantics |
| Rust | `nn_continuum/rust/` (`bloch.rs`, `field.rs`, `kernel.rs`, `phenom.rs`, `qtm.rs`, `dsl.rs`) | independent re-implementation; `rust_out.json` is compared against Python in gate V10 |
| SystemVerilog | `nn_continuum/rtl/` (`cn_wave_accel*.v`, `cn_qtm_sched.v`, `cn_gate_lane.v`, `cn_cont_lane.v`, testbenches) | hardware-facing form; `p3_smv/p3_qtm_sched.smv` adds a model-checkable scheduler |

Gate V10 asserts `py_p1 == rs_p1` exactly (`diff=0.00e+00` observed) — the cross-language
claim is tested, not asserted.

### 5.6 Research harness

`p0_*`, `p1_*`, `p2_*`, `p3_*`, `t2_*`, `t4_*` are ablations, seed studies,
baselines, noise sweeps, safety BFS, sampling-bound checks, and cosim traces. They
write into `weights/`, `p2_out/`, `t4_out/` — **tracked files**. Run them in a copy
if you need the tree to stay byte-identical.

---

## 6. `sim_brh` — RTL testbenches

Three self-checking Verilog testbenches, one behaviour each:

| File | Covers | Expected trace (from the header comment) |
|---|---|---|
| `tb_branch.v` | BEQ / BNE / JMP / JAL | directed + random branch/jump sequences |
| `tb_brh_e2e.v` | end-to-end branch replay, RTL vs Python (`test_branch.qs`) | `JMP→3`, `BEQ r0,r0` taken→`6`, `BNE r0,r0` not taken→`7`, `NOP→8`, `JAL r7`→`r7=9, PC=12`, `HALT` |
| `tb_lsu_e2e.v` | LD/ST end-to-end | `JAL r1`→`r1=1, PC=2`; `NOP` flushed; `ST`; `LD r2`→`1`; `NOP`; `HALT` |

They `include "qis_pkg.vh"` and instantiate `qis_*` modules from `../qis_rtl/`, a
directory **not present in this export**. Consequently `sim_brh` is documentation
of the hardware contract plus reusable testbenches; it cannot be simulated here.

---

## 7. Test seams

| Seam | Location | Cost | What it catches |
|---|---|---|---|
| Provenance hashes | `verify.py:37` | ~1 s | accidental modification of any exported file (393 hashes) |
| Python compile | `verify.py:56` | ~3 s | syntax errors across all 269 `.py` files, isolated tmp `pyc` |
| README link resolution | `verify.py:78` | <0.1 s | dead relative links in the top-level README |
| Import smoke | CI + [README Quick start](https://github.com/yuhang997613/wave-domain#quick-start) | ~10 s (with torch) | broken import graph, missing required deps |
| Operator demo | CI | ~2 s | semantic regressions in the 8 operators |
| `wave_domain` pytest | `pytest wave_domain/wave_domain/tests` | ~85 s | behaviour of runtime, comm, sync, HDL, federated, viz |
| `nn_continuum` gates | `nn_continuum/python/verify.py` | ~60 s | numeric cross-implementation agreement (V1–V15) |

Three practical rules that are load-bearing:

1. **Never run the full suite against a checkout you need pristine.**
   `test_benchmarks.py::test_export_default` writes
   `benchmarks/results/comparison_report.{md,json}` into the package tree, which
   changes two provenance-tracked files and makes `verify.py` fail.
2. **Give pytest a fresh `--basetemp`** when `%TEMP%\pytest-of-<user>` is
   restricted; otherwise four `tmp_path` tests error with `PermissionError`
   (environment, not code).
3. **`nn_continuum/verify.py` writes `../verify_results.json`** — a tracked file.
   Copy `nn_continuum/` to a scratch directory and run there.

CI reflects rule 1: it runs only `verify.py`, the import smoke, and the operator
demo — all read-only.

---

## 8. End-to-end data flow

One trace through every layer, as executed by the smoke demo:

```text
string_world.ComplexTensor            (numpy complex, physics state)
        │ wave_domain.comm.wave_tensor_bridge  (amplitude/phase split)
        ▼
ComplexWaveTensor                     (torch tensors, A ≥ 0, φ ∈ ℝ)
        │ WaveDomainSystem.run_step phase 2
        ▼
WaveAgent._perception ──► stacked batch ──► shared NN ──► action
        │ phase 5                              │ phase 6
        ▼                                      ▼
KuramotoModel.sync → order_parameter    EmotionEmergenceEngine.step
        │
        ▼
weave_bridge.core.operators.encode    (torch → numpy complex128)
        ▼
WavePacket(psi, origin, domain, …)
        │ synchronize / fuse / entropy        (protocol, no torch)
        ▼
WavePacket  ──► WaveKPI.measure  ──► registry.get(subsystem).decode ──► foreign type
```

The torch→NumPy crossing at `encode` is the single boundary between the two halves
of the repository; nothing else needs to know about both.

---

## 9. Invariants worth preserving

1. `ComplexWaveTensor.amplitude ≥ 0`, `amplitude.shape == phase.shape`, single device.
2. `norm` is preserved by `propagate`, `normalize`, and phase-only ops.
3. `WavePacket.psi.dtype` is `complex128` after construction, always.
4. `WavePacket.entropy` is Shannon entropy of the Born-rule distribution.
5. A bridge never raises on a missing foreign module — it degrades
   (`BridgeStatus.DEGRADED`). *Exception: see `thousand_crane_bridge.py:85`, which
   violates this and is filed as a defect.*
6. `weave_bridge` imports only `numpy` at package level; `torch` appears only inside
   optional integrations.
7. `PROVENANCE.json` is immutable; editing any tracked file breaks the gate.
8. `WaveDomainConfig` has no global singleton; configuration is passed, never ambient.

## 10. Extension points

| Want to… | Do this |
|---|---|
| add a subsystem to the wire format | `weave_bridge.register_subsystem(name, encode_fn, decode_fn)` |
| add a framework bridge | subclass `integration.bridges.BridgeBase`, implement the three `_` hooks |
| add a physics domain | extend `wavefield.FieldCube` `D` axis and `nn_continuum` drive specs |
| add a scheduling profile | extend `pcu_virtual_env` profile table; gates V11/V13 will exercise it |
| add a generated hardware block | `hdl/verilog_gen.py` `ModuleSpec` or `hdl/pcu_mesh_gen.py` |
| grow the test surface | prefer pytest under `wave_domain/wave_domain/tests/`; script-style `main()` suites are not collected |
