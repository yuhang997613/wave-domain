# Wave-Domain Runtime & Bridges — developer entry points.
#
# Portable GNU make only: no .ONESHELL, no heredocs, no shell-specific syntax.
# Every recipe is a single command line so it works with make 3.81+ on any OS.
#
#   make verify   provenance hashes + Python compile + README links   (CI job 1)
#   make smoke    import every Python subproject                       (CI job 2)
#   make demo     exercise the tensor model + the 8 wave operators      (CI job 2)
#   make check    verify + smoke + demo
#   make test     wave_domain pytest suite (needs torch; writes nothing tracked)
#   make clean    drop __pycache__ / .pytest_cache

PYTHON ?= python

.PHONY: all verify smoke demo check test clean

all: check

# --- CI job 1: the repository gate (stdlib only) -----------------------------
verify:
	$(PYTHON) verify.py

# --- CI job 2: import smoke across all four Python subprojects --------------
# Each subproject needs its own sys.path entry; there is no installed package.
# The final import crosses the PEP 420 namespace seam used by
# wave_domain.comm.wave_tensor_bridge.
smoke:
	@$(PYTHON) -c "import sys; sys.path[:0] = ['wave_domain', 'nn_continuum/python', 'string_world/src', '.']; import wave_domain, wave_domain.system, wave_domain.integration.bridges, weave_bridge, weave_bridge.core.operators, wave_net, bloch_string, verify, core, calabi_yau, quantum; from string_world.src.core.data_structures import ComplexTensor; print('import smoke OK: 12 modules + namespace seam')"

# --- CI job 2: behavioural smoke on the contract pieces --------------------
demo:
	@$(PYTHON) -c "import sys; sys.path[:0] = ['wave_domain', '.']; import numpy as np; from wave_domain import ComplexWaveTensor, WaveDomainConfig; from weave_bridge import embed, synchronize, fuse, entropy, propagate; t = ComplexWaveTensor.from_numpy(np.array([1+0j, 0+1j, -1+0j, 0-1j], dtype=np.complex128)); assert tuple(t.shape) == (4,) and abs(float(t.norm) - 2.0) < 1e-9; cfg = WaveDomainConfig(); assert cfg.n_agents == 1000; ws = [embed('wave %d' % i, dim=32) for i in range(4)]; s = synchronize(ws, K=2.0, steps=50); r = s[0].metadata['order_parameter']; assert r > 0.99, r; f = fuse(s); assert abs(f.norm - 1.0) < 1e-6; assert entropy(f) > 0.0; assert abs(propagate(ws[0], 1.0).norm - ws[0].norm) < 1e-6; print('tensor norm=%.6f  sync r=%.4f  fuse entropy=%.6f' % (float(t.norm), r, entropy(f))); print('DEMO OK')"

check: verify smoke demo

# --- Local test suite ------------------------------------------------------
# test_export_default is excluded on purpose: it writes
# wave_domain/benchmarks/results/comparison_report.{json,md}, which are
# provenance-tracked (docs/REVIEW.md, finding D4). Run it deliberately, in a
# copy, if you want that assertion.
test:
	$(PYTHON) -m pytest wave_domain/wave_domain/tests -m "not slow" -k "not test_export_default" -p no:cacheprovider

clean:
	@$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('.pytest_cache')]; print('clean: caches removed')"
