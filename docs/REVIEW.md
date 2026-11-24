# Review — Wave-Domain Runtime & Bridges

**Verdict: ACCEPT WITH DEFECTS.** The repository gate (`python verify.py`) passes,
all four Python subprojects import, and the core data model plus bridge protocol
behave correctly end-to-end. Twelve findings are filed below: two are real code
defects that fail 10 of the 400 executed tests (406 collected), four are
packaging/export gaps, six are informational. None of them is a data-loss or
security issue, and none blocks using the runtime or the bridge layer as a library.

Every command in this document was run on this checkout with CPython 3.13.5 on
Windows 11. Exit codes are reported as observed.

---

## 1. Method

| Stage | What was done |
|---|---|
| Static recon | AST walk over all 269 Python files (`ast.parse`, class/function extraction, third-party import census); read `verify.py`, `PROVENANCE.json`, all five subproject trees |
| Gate | `python verify.py` before and after every mutation |
| Import smoke | 12 modules across 4 subprojects, each with its correct `sys.path` |
| Behaviour | One demo exercising `ComplexWaveTensor`, `WaveDomainConfig`, `embed`, `synchronize`, `fuse`, `entropy`, `propagate` |
| Tests | `wave_domain` pytest suite (`-m "not slow"`), targeted re-runs, `nn_continuum` V1–V15 gate in a scratch copy |
| CLI | `python -m weave_bridge {version,list,info,demo}` |
| Hygiene | Tree restored byte-exactly after a test wrote two tracked result files (§3, E7) |

Constraints observed throughout: no network, no `pip`, no `git` write commands,
`PROVENANCE.json` untouched, no file created or modified outside
`README.md`, `docs/*.md`, `Makefile`, `.github/workflows/*.yml`. Scratch scripts and
scratch copies were written to `%TEMP%` only.

---

## 2. Evidence

### 2.1 Repository gate

```console
$ python verify.py
ok   provenance
ok   python-compile
ok   readme-links
PASS
[exit=0]
```

393 provenance hashes verified, 269 Python files compiled, README links resolved.

### 2.2 Import smoke — 12/12

| Module | `sys.path` entry | Result |
|---|---|---|
| `wave_domain` (`__version__` 0.1.0) | `wave_domain/` | OK |
| `wave_domain.core.wave_tensor` | `wave_domain/` | OK |
| `wave_domain.system` | `wave_domain/` | OK |
| `wave_domain.integration.bridges` | `wave_domain/` | OK |
| `weave_bridge` (`__version__` 1.0.0) | repo root | OK |
| `weave_bridge.core.operators` | repo root | OK |
| `wave_net` | `nn_continuum/python/` | OK |
| `bloch_string` | `nn_continuum/python/` | OK |
| `verify` | `nn_continuum/python/` | OK |
| `core` (`__version__` 0.1.0) | `string_world/src/` | OK |
| `calabi_yau` | `string_world/src/` | OK |
| `quantum` (`__version__` 0.1.0) | `string_world/src/` | OK |

`12/12 imports OK [exit=0]`. Namespace-package form also verified:
`from string_world.src.core.data_structures import ComplexTensor` with the repo root
on `sys.path` → `OK [exit=0]`.

### 2.3 Behaviour demo

```console
ComplexWaveTensor shape=(4,) device=cpu norm=2.000000 dtype=torch.float64
config: n_agents=1000 n_pcu=10000 device=cpu world_dt=0.01
embed: dim=32 origin=text domain=embedding norm=1.000000
synchronize: r=1.0000
fuse: shape=(32,) entropy=3.075425
propagate: t=1.0 norm=1.000000
DEMO OK
[exit=0]
```

Norm preservation across `propagate`, full synchronization (`r = 1.0`) after 50
Kuramoto steps, and a well-formed fused packet all hold.

### 2.4 `wave_domain` test suite

```console
$ python -m pytest wave_domain/wave_domain/tests -q -m "not slow" -p no:cacheprovider
10 failed, 377 passed, 9 skipped, 6 deselected, 7 warnings, 4 errors in 83.06s
[exit=1]
```

| Outcome | Count | Cause |
|---|---|---|
| passed | 377 | — |
| failed | 8 | **D1** `NameError: ThousandCraneCoordinator` |
| failed | 2 | **D2** `TypeError: Unsupported type: <class 'complex'>` |
| error | 4 | **E4** pytest `tmp_path` ACL (`PermissionError`), environment only |
| skipped | 9 | pre-existing skips (optional deps/GPU) |

Targeted confirmation:

```console
$ python -m pytest .../test_quantum.py -q
10 passed, 1 warning in 8.22s
[exit=0]

$ python -m pytest .../TestGlobalConfig .../test_export_to_file -q --basetemp=<fresh>
8 passed, 1 warning in 11.48s
[exit=0]

$ python -m pytest .../test_thousand_crane_bridge_registration .../test_bridge_load_world_state .../TestGlobalConfig::test_load_save_yaml -q --tb=line
thousand_crane_bridge.py:85: NameError: name 'ThousandCraneCoordinator' is not defined
wave_tensor.py:217: TypeError: Unsupported type: <class 'complex'>
ERROR at setup of TestGlobalConfig.test_load_save_yaml
E   PermissionError: [WinError 5] 拒绝访问: '...\Temp\pytest-of-lenovo'
2 failed, 1 error in 1.91s
[exit=1]
```

The 4 `tmp_path` errors **disappear** with a fresh `--basetemp` (8 passed), so they
are host-environment ACLs, not repository behaviour.

### 2.5 `nn_continuum` gates

Scratch copy at `%TEMP%\wd_nncopy` (its `verify.py` writes `../verify_results.json`,
a tracked file):

```console
$ python verify.py
[PASS] V1 弦连续化往返 ... [PASS] V11 虚拟PCU环境/压力剖面
[FAIL] V9 既有资产耦合核对: 0/20 项存在且含关键符号
[FAIL] V12 波网络训练收益: FileNotFoundError: ...\nn_continuum\examples\wave_policy.nnqs
[FAIL] V13 未见剖面自适应: FileNotFoundError: ...\examples\wave_policy.nnqs
[PASS] V14 全栈深度特征
[FAIL] V15 泛化强化(深度接入+随机化): FileNotFoundError: ...\examples\wave_policy.nnqs
===== nn_continuum verify: 11/15 PASS =====
[exit=1]
```

The committed `nn_continuum/verify_results.json` records **15/15 PASS**
(`V9: 20/20`, `V12 gain=+7.75`, `V13 adapt_gain=+38.33`, `V15 deep-vs-base +6.9`) —
obtained upstream where `nn_continuum/examples/`, `qis_rtl/`, `qslc/`, `docs/`,
`qis_spec/` existed. The delta is an **export gap (E1/E2)**, not a regression.

### 2.6 CLI

```console
$ python -m weave_bridge version
WeaveBridge v1.0.0 (Full-Bridge-8-Subsystems)          [exit=0]

$ python -m weave_bridge list
  - numpy / papercrane / weave_summer_os / qslc        [exit=0]

$ python -m weave_bridge info "hello wave"
  origin=text  domain=embedding  shape=(16,)  norm=1.000000  entropy=2.035740   [exit=0]

$ python -m weave_bridge demo
python: can't open file '...\wave-domain\examples\weaving_e2e.py': [Errno 2]     [exit=2]
```

---

## 3. Findings

### D1 — Unguarded optional dependency crashes the ThousandCrane bridge (High)

`wave_domain/wave_domain/comm/thousand_crane_bridge.py:34-40` imports
`ThousandCraneCoordinator` inside `try/except ImportError` and sets
`HAS_THOUSAND_CRANE = False` on failure — but `:85` constructs the symbol
unconditionally:

```python
try:
    from papercrane.thousand_crane import (ThousandCraneCoordinator, ...)
    HAS_THOUSAND_CRANE = True
except ImportError:
    HAS_THOUSAND_CRANE = False
...
        self.crane_coordinator = ThousandCraneCoordinator(   # line 85 — NameError
            hb_timeout=hb_timeout, max_entangled_peers=8
        )
```

Evidence: 8 failures, all `test_thousand_crane_bridge_*`
(`test_phase7_integration.py`), all `NameError: name 'ThousandCraneCoordinator' is
not defined`.

Impact: the module is unusable whenever `papercrane` is absent — which is the
normal state of this export and of any consumer that has not installed the
monorepo. It also violates the repository's own degradation invariant
(ARCHITECTURE §9.5).

Fix: gate the construction (`if HAS_THOUSAND_CRANE: … else: coordinator = None`
plus a `DEGRADED` status), or raise a typed `BridgeUnavailableError` at
construction time so callers can catch it deliberately. Guarding beats silent
`None` — `rtl_wave_comm` already depends on the coordinator's methods.

### D2 — `ComplexWaveTensor.__add__` rejects complex scalars (High)

`wave_domain/wave_domain/core/wave_tensor.py:204-218`:

```python
if isinstance(other, ComplexWaveTensor):   ...   # ok
elif isinstance(other, (int, float)):      ...   # ok — amplitude only
else:
    raise TypeError(f"Unsupported type: {type(other)}")
```

Evidence: 2 failures — `test_phase7_route4.py::test_bridge_load_world_state`,
`::test_full_pipeline_world_state_roundtrip` — both
`TypeError: Unsupported type: <class 'complex'>` at `wave_tensor.py:217`.

Impact: adding a scalar `complex` to a field is the most natural way to express a
uniform offset/phase kick, and it fails. Users must know to build a
`ComplexWaveTensor` first.

Fix: accept `complex` and `np.complexfloating` by adding in the complex domain
(`from_complex(self.complex_data + other)`) — note the current scalar branch adds
to *amplitude*, which is a different semantic, so the two branches should be
documented or unified.

### D3 — `from_complex` docstring promises NumPy support it does not have (Medium)

`wave_tensor.py:80-91` says "兼容: string_world ComplexTensor, numpy复数数组" but
calls `data.is_complex()`, a `torch.Tensor`-only method.

Reproduction (this session):

```console
>>> ComplexWaveTensor.from_complex(np.array([1+0j, 0+1j]))
AttributeError: 'numpy.ndarray' object has no attribute 'is_complex'
```

Fix: accept `np.ndarray` by routing to `from_numpy`, or correct the docstring and
add a type check that raises `TypeError("use from_numpy for ndarray")`.

### D4 — A test writes into the packaged results directory (Medium)

`wave_domain/wave_domain/tests/test_benchmarks.py:266`
(`TestComparisonReport::test_export_default`) calls
`report.export_default(WAVE_DOMAIN_DIR / "benchmarks")`; `comparison_report.py:302`
then writes `<…>/benchmarks/results/comparison_report.{md,json}`.

Evidence: after the full suite run, `git status --short` showed

```text
 M wave_domain/wave_domain/benchmarks/results/comparison_report.json
 M wave_domain/wave_domain/benchmarks/results/comparison_report.md
```

Both are provenance-tracked, so any full-suite run in CI would fail `verify.py`
afterwards. Restored byte-exactly from the git object store (Python/zlib, no `git`
command), then re-confirmed: `git status` clean, `python verify.py` → PASS.

Fix: pass `tmp_path` (the sibling `test_export_to_file` already does). This is a
one-line test fix and is the reason the CI workflow runs only read-only checks.

### E1 — `nn_continuum` gates need un-exported assets (Medium; export gap)

V12/V13/V15 read `nn_continuum/examples/wave_policy.nnqs`
(`p0_common.py:108`, `train_wave_scheduler.py:133`, `train_par.py:87,119`); the
`examples/` directory was not exported (absent from `PROVENANCE.json`). V9
(`weave_check.py`) checks 20 sibling monorepo assets and reports `0/20`.

Impact: standalone `nn_continuum` verification is capped at 11/15. The committed
`verify_results.json` documents the upstream 15/15.

Fix (pick one): export `nn_continuum/examples/wave_policy.nnqs`; or initialise
`train_wave_scheduler` from a synthetic program when the file is absent; or mark
V12/V13/V15 as `SKIP (asset absent)` instead of `FAIL`.

### E2 — `weave_bridge` CLI subcommands point at non-exported paths (Medium; export gap)

`weave_bridge/__main__.py:44,52,60` shell out to `examples/weaving_e2e.py`,
`benchmarks/benchmark_p5.py`, `tests_weaving/`. None exist in this export
(`tests_weaving`, `benchmarks`, `examples` → `exists=False`), so `demo` exits 2 and
`bench`/`test` would too.

Fix: either export those three directories, or make the subcommands fail with a
clear message (`these assets ship with the monorepo; see docs/LAYOUT.md`).

### E3 — `sim_brh` cannot be simulated in this repository (Medium; export gap)

All three testbenches `include "qis_pkg.vh"` and instantiate `qis_*` modules from
`../qis_rtl/`, which is not present. They are therefore usable only as
documentation of the expected branch/LSU traces, not as a runnable test.

### E4 — Four `tmp_path` tests error on a restricted `%TEMP%` (Low; environment)

`PermissionError: [WinError 5] …\Temp\pytest-of-lenovo` at fixture setup. With
`--basetemp=<fresh dir>` the same 8 tests pass. No repository change needed; noted
so CI and contributors do not misdiagnose it as a code failure.

### F1 — Zero-byte module silently removes `WaveFunction` (Low)

`string_world/src/quantum/quantum_core.py` is 0 bytes. `quantum/__init__.py:20-23`
guards the import with `except ImportError: pass`, yet `__all__` still advertises the
name:

```console
quantum.__all__ = ['QuantumNeuralPair', 'WaveFunction', 'SchrodingerSolver', 'EntanglementManager']
has WaveFunction attr: False
from quantum import WaveFunction: FAIL ImportError cannot import name 'WaveFunction'
```

Impact: wildcard/`from x import` consumers break, and the package's advertised API
is a lie. Fix: implement or drop the symbol (and the `__all__` entry).

### F2 — Overlapping application modules with clashing class names (Low)

| Pair | Shared name |
|---|---|
| `apps/affective_computing.py` (663 L) vs `apps/emotion_computing.py` (618 L) | `EmotionRecognizer` (defined at `:32` and `:81`) |
| `apps/physical_sim.py` (569 L) vs `apps/physics_simulation.py` (860 L) | world/scenario concepts |

Two classes with the same name and different signatures in one package is a trap
for `import *` and for readers. Fix: rename the newer pair, or re-export one from
the other with a deprecation note.

### F3 — Documentation/metadata drift in `weave_bridge` (Low)

`weave_bridge/README.md` states "版本: v1.1.0", "239 通过", and references
`tests_weaving/`, `examples/`, `benchmarks/`; `weave_bridge/__init__.py` states
`__version__ = "1.0.0"`. Trust the code: **1.0.0**.

### F4 — No packaging metadata (Informational)

No `pyproject.toml`, no `setup.py`, no root pytest configuration. Every subproject
needs a hand-managed `sys.path` entry (see README Limitation 1). This is a
deliberate property of the fine-grained export, not an accident, but it means
`pip install .` and `import wave_domain` do not work out of the box.

### F5 — Benchmark surfaces are optional-dependency shaped (Informational)

`benchmarks/baselines.py` degrades to `NumpyBaseline` unless torch/TensorFlow/JAX
import; `cuda_validator.py` skips GPU work without `cupy`/`nvidia-smi`;
`hardware_compare.py` is documented as ESTIMATE-only. Any performance number from
this repo should be read with the producing module's availability in mind — I did
not benchmark anything myself, so no performance claim is made in this review.

### F6 — Untested surface (Informational)

400 of 406 collected `wave_domain` tests were exercised here (6 `slow` tests
deselected); the 9 skips were not examined. `string_world/examples/` (33 scripts,
research bench) and most of `nn_continuum`'s `p0/p1/p2/p3/t2/t4` harnesses have no
automated gate in this export.

---

## 4. What holds up

- **The data model is sound.** Amplitude/phase storage with derived complex view,
  `A ≥ 0` and shape invariants enforced in `__post_init__`, norm preserved through
  propagation, Born-rule probability, entropy — the demo confirms all of it.
- **The two-layer split is real.** `weave_bridge` imports only `numpy` at package
  level; `torch` is confined to `wave_domain` and optional integrations. Verified by
  reading the import graph, not just the docs.
- **The degradation contract is implemented** in `integration/bridges.py`
  (`BridgeStatus`, `BridgeCircuitBreaker`, `_record_event`, `health()`) and tested by
  `tests/test_integration_robust.py` (which passes). D1 is the one place the
  contract is bypassed.
- **The provenance gate is honest.** It checks 393 hashes and immediately caught the
  one test-induced mutation (D4); restoring those bytes made it pass again.
- **Cross-language consistency is tested, not asserted.** `nn_continuum` V10
  compares Python and Rust outputs (`diff=0.00e+00` observed).
- **Failure modes are visible.** 377 passing tests, explicit skips for optional
  dependencies, and CLI subcommands that fail loudly rather than silently.

---

## 5. Test matrix (as observed)

| Suite | Command | Result | Exit |
|---|---|---|---|
| Provenance + compile + links | `python verify.py` | PASS | 0 |
| Import smoke (12 modules) | see §2.2 | 12/12 OK | 0 |
| Core demo | see §2.3 | `DEMO OK` | 0 |
| `wave_domain` suite (not slow) | `pytest wave_domain/wave_domain/tests -m "not slow"` | 377 passed / 10 failed / 9 skipped / 4 errors | 1 |
| `test_quantum.py` | `pytest …/test_quantum.py -q` | 10 passed | 0 |
| `tmp_path` subset, fresh basetemp | `pytest … --basetemp=<fresh>` | 8 passed | 0 |
| ThousandCrane subset | `pytest …::test_thousand_crane_bridge_registration` | fail (D1) | 1 |
| Route-4 world-state subset | `pytest …::test_bridge_load_world_state` | fail (D2) | 1 |
| `nn_continuum` gates | `python verify.py` (scratch copy) | 11/15 PASS | 1 |
| `weave_bridge` CLI | `version` / `list` / `info` | OK | 0 |
| `weave_bridge` CLI | `demo` | missing asset | 2 |
| `string_world` namespace import | `from string_world.src.core…` | OK | 0 |

---

## 6. Priority

| # | Action | Effort | Why now |
|---|---|---|---|
| 1 | Fix D2 (`__add__` complex scalar) | 5 lines | silently breaks a natural operator; 2 tests |
| 2 | Fix D1 (guard `ThousandCraneCoordinator`) | 10 lines | 8 tests; violates the degradation invariant |
| 3 | Fix D4 (`test_export_default` → `tmp_path`) | 1 line | unblocks running the full suite in CI |
| 4 | Correct D3 docstring or accept ndarray | 3 lines | prevents the most likely first-user error |
| 5 | Either export `nn_continuum/examples/wave_policy.nnqs` + `weave_bridge/{examples,benchmarks,tests_weaving}` or mark E1/E2 as SKIP with a message | export policy decision | closes 4 gate failures and 3 broken CLI verbs |
| 6 | F1 (`WaveFunction`) | implement or drop | API honesty |
| 7 | F2 (rename clashing classes) | mechanical | readability |
| 8 | F3 (version/docstring sync) | 1 line | low cost |

## 7. What would change this verdict

- **Downgrade** if the missing-`papercrane` path is reachable in production (it is
  the default path in this repository): D1 then becomes a hard availability bug
  rather than a test failure.
- **Downgrade** if `verify.py` is treated as the only gate in CI while the
  `wave_domain` suite is expected green — it is not, for the reasons in §4 of the
  test matrix.
- **Upgrade to ACCEPT** once D1/D2/D4 land and E1/E2 are resolved by export or by
  explicit SKIP semantics: on that tree the suite should be 387 passed / 0 failed
  with the same 9 skips, and `nn_continuum` 15/15.
- **No change** from performance claims: nothing here was benchmarked by me.
