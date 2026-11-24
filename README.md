# Wave-Domain Runtime & Bridges

Wave-domain data model and runtime, cross-paradigm bridges, string-world simulation, NN continuum and BRH simulation.

> One repository, one subproject. Part of a fine-grained portfolio extracted
> from the WeaveSummer monorepo (source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`).

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `string_world` | 148 | 1700 KiB |
| `wave_domain` | 115 | 1536 KiB |
| `nn_continuum` | 101 | 748 KiB |
| `weave_bridge` | 26 | 162 KiB |
| `sim_brh` | 3 | 29 KiB |

393 files, 4.1 MiB.

## Quick start

```bash
git clone https://github.com/yuhang997613/wave-domain.git
cd wave-domain
python verify.py
```

## Verification

`python verify.py` checks every file hash in `PROVENANCE.json`, compiles the
Python sources and resolves README links. CI runs the same check.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every file's
source path, source hash and export hash is recorded in `PROVENANCE.json`.

## License

MIT.
