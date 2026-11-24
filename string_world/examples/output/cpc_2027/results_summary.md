# CPC 2027 experiments - numerical summary (real run, 2026-08-23)

## P1  PDG rho-meson spectrum validation

| n | PDG state | m_exp (GeV) | err (GeV) | HW default | HW fit B | SW default | SW fit B |
|---|-----------|------------|-----------|------------|----------|------------|----------|
| 1 | rho(770) | 0.7753 | 0.0002 | 0.7214 | 0.4315 | 1.7321 | 0.9444 |
| 2 | rho(1450) | 1.4650 | 0.0250 | 1.6560 | 0.9904 | 2.2361 | 1.2192 |
| 3 | rho(1700) | 1.7200 | 0.0200 | 2.5961 | 1.5526 | 2.6458 | 1.4426 |
| 4 | rho(1900) | 1.9090 | 0.0170 | 3.5374 | 2.1155 | 3.0000 | 1.6357 |
| 5 | rho(2150) | 2.0070 | 0.0300 | 4.4793 | 2.6788 | 3.3166 | 1.8084 |

Fit A (pure PDG errors): Lambda_QCD = 0.32102 +/- 0.000095 GeV, chi2/dof = 5989.58 (p = 0.00e+00)

Fit B (5% model-resolution floor): Lambda_QCD = 0.17941 +/- 0.004317 GeV, chi2/dof = 41.39 (p = 0.00e+00)

Soft wall fit B: c = 0.14864 +/- 0.007229 GeV2, chi2/dof = 12.58 (p = 3.09e-10); default c = 0.5 GeV2 has rms_rel_dev = 0.7540

## P2  Monte-Carlo uncertainty propagation (seed 2027, N = 20000)

- eta/s (finite-coupling, lambda ~ N(10,3)): median = 0.13047, 68% CI [0.11384, 0.16570]; KSS = 0.0796; P(eta/s > 0.12) = 0.709
- lambda for 10% correction: 34.5; for 25% correction: 18.7
- hard-wall m1 (Lambda_QCD ~ N(0.3,0.02)): median = 0.7216 GeV, 68% CI [0.6744, 0.7699] GeV vs PDG rho(770) = 0.77526 GeV

## P3  Golden-vector reproducibility test (rel tolerance 10^-3)

Overall: **PASS**

| observable | golden | recomputed | rel dev |
|-----------|--------|-----------|---------|
| hard_wall_m1_GeV | 0.721 | 0.7215 | 6.93e-04 |
| soft_wall_m1_GeV | 1.732 | 1.732051 | 2.90e-05 |
| regge_slope_GeV2 | 2.0 | 2.0 | 0.00e+00 |
| entropy_density_GeV3 | 1.199 | 1.199157 | 1.31e-04 |
| energy_density_GeV4 | 0.27 | 0.26981 | 7.03e-04 |
| pressure_GeV4 | 0.09 | 0.089937 | 7.03e-04 |
| eta_over_s | 0.0796 | 0.079577 | 2.83e-04 |
| jet_quenching_GeV2_per_fm | 1.07 | 1.06896 | 9.72e-04 |
| cv_slope | 0.6366 | 0.63662 | 3.10e-05 |
| cv_r2 | 1.0 | 1.0 | 0.00e+00 |
| rhic_chi2_per_dof | 1.611 | 1.611409 | 2.54e-04 |
| lhc_chi2_per_dof | 1.809 | 1.808917 | 4.60e-05 |
| ligo_chi2_per_dof | 0.002667 | 0.002667 | 1.25e-04 |
