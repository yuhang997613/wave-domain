# Test Report

_Generated at 2026-08-14T23:30:42_

## 1. Baseline Frameworks
| name        | init_time_s | step_time_s | total_time_s | memory_bytes | throughput_eps | problem_size | steps |
|-------------|-------------|-------------|--------------|--------------|----------------|--------------|-------|
| numpy       | 0.0008786   | 0.0005091   | 0.001024     | 543216       | 2e+06          | 32           | 2     |
| pytorch     | 0.00048     | 0.0002673   | 0.0005404    | 1158         | 3.79e+06       | 32           | 2     |
| wave_domain | 0.01053     | 0.0005096   | 0.001026     | 36939        | 1.996e+06      | 32           | 2     |


### Speedup vs NumPy (step_time)

### Speedup (×)

| label | value | bar |
|-------|------:|-----|
| numpy | 1.000 | █████████████████████ |
| pytorch | 1.904 | ████████████████████████████████████████ |
| wave_domain | 0.999 | █████████████████████ |


### Scaling (step_time vs problem_size)

### Line: step_time (s) vs problem_size
```
|x                                                          
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|                                                           
|o                                                          
+-----------------------------------------------------------
                        problem_size
y-axis: step_time (s)  range=[0.0002673, 0.0005096]
legend: pytorch=o wave_domain=* numpy=x
```


## 2. CPU vs GPU
| name       | cpu_time_s | gpu_time_s | speedup | efficiency | cpu_memory_bytes | gpu_memory_bytes | gpu_device                         | problem_size | steps |
|------------|------------|------------|---------|------------|------------------|------------------|------------------------------------|--------------|-------|
| cpu_vs_gpu | 0.0006599  | 0.001297   | 0.5087  | 0.1017     | 55632            | 8683520          | NVIDIA GeForce RTX 5070 Laptop GPU | 32           | 2     |


## 3. Hardware Comparison (TPU / FPGA / ASIC)
| name | hardware | config           | peak_flops | effective_flops | compute_time_s | memory_time_s | latency_s | throughput_flops | power_w | perf_per_w | hbm_bandwidth_gbs | compute_bound | luts    | dsps | bram_mb | frequency_mhz | macs_per_cycle | tile_size | cycles_compute | cycles_memory | cycles_total | parallel_units | frequency_ghz | on_chip_memory_mb |
|------|----------|------------------|------------|-----------------|----------------|---------------|-----------|------------------|---------|------------|-------------------|---------------|---------|------|---------|---------------|----------------|-----------|----------------|---------------|--------------|----------------|---------------|-------------------|
| TPU  | TPU      | TPU-v4-like      | 1.762e+16  | 8.808e+15       | 2.39e-10       | 1.092e-07     | 1.092e-07 | 1.928e+13        | 170     | 1.134e+11  | 1200              | False         | —       | —    | —       | —             | —              | —         | —              | —             | —            | —              | —             | —                 |
| FPGA | FPGA     | FPGA-Versal-like | —          | —               | —              | —             | 1.505e-05 | 1.399e+11        | 75      | 1.865e+09  | —                 | —             | 1000000 | 3000 | 100     | 300           | 3000           | 54        | 419            | 4096          | 4515         | —              | —             | —                 |
| ASIC | ASIC     | ASIC-WeaveSummer | 2.048e+12  | 5.12e+11        | 4.112e-06      | 2.621e-07     | 4.112e-06 | 5.12e+11         | 60      | 8.533e+09  | —                 | True          | —       | —    | —       | —             | —              | —         | —              | —             | —            | 1024           | 1             | 64                |


### Hardware Radar (normalized)

```svg
<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
<rect width="360" height="360" fill="white"/>
<polygon points="180.0,142.5 217.5,180.0 180.0,217.5 142.5,180.0" fill="none" stroke="#ddd"/>
<polygon points="180.0,105.0 255.0,180.0 180.0,255.0 105.0,180.0" fill="none" stroke="#ddd"/>
<polygon points="180.0,67.5 292.5,180.0 180.0,292.5 67.5,180.0" fill="none" stroke="#ddd"/>
<polygon points="180.0,30.0 330.0,180.0 180.0,330.0 30.0,180.0" fill="none" stroke="#ddd"/>
<line x1="180" y1="180" x2="180.0" y2="30.0" stroke="#ccc"/>
<line x1="180" y1="180" x2="330.0" y2="180.0" stroke="#ccc"/>
<line x1="180" y1="180" x2="180.0" y2="330.0" stroke="#ccc"/>
<line x1="180" y1="180" x2="30.0" y2="180.0" stroke="#ccc"/>
<text x="180.0" y="30.0" text-anchor="middle" font-size="12" fill="#333">Throughput</text>
<text x="330.0" y="180.0" text-anchor="middle" font-size="12" fill="#333">Perf/W</text>
<text x="180.0" y="330.0" text-anchor="middle" font-size="12" fill="#333">Low Latency</text>
<text x="30.0" y="180.0" text-anchor="middle" font-size="12" fill="#333">Memory Capacity</text>
<polygon points="180.0,30.0 330.0,180.0 180.0,330.0 30.0,180.0" fill="#1f77b4" fill-opacity="0.15" stroke="#1f77b4" stroke-width="2"/>
<circle cx="180.0" cy="30.0" r="3" fill="#1f77b4"/>
<circle cx="330.0" cy="180.0" r="3" fill="#1f77b4"/>
<circle cx="180.0" cy="330.0" r="3" fill="#1f77b4"/>
<circle cx="30.0" cy="180.0" r="3" fill="#1f77b4"/>
<text x="350" y="20" text-anchor="end" font-size="12" fill="#1f77b4">■ TPU</text>
<polygon points="180.0,178.9 182.5,180.0 180.0,181.1 167.5,180.0" fill="#ff7f0e" fill-opacity="0.15" stroke="#ff7f0e" stroke-width="2"/>
<circle cx="180.0" cy="178.9" r="3" fill="#ff7f0e"/>
<circle cx="182.5" cy="180.0" r="3" fill="#ff7f0e"/>
<circle cx="180.0" cy="181.1" r="3" fill="#ff7f0e"/>
<circle cx="167.5" cy="180.0" r="3" fill="#ff7f0e"/>
<text x="350" y="38" text-anchor="end" font-size="12" fill="#ff7f0e">■ FPGA</text>
<polygon points="180.0,176.0 191.3,180.0 180.0,184.0 172.0,180.0" fill="#2ca02c" fill-opacity="0.15" stroke="#2ca02c" stroke-width="2"/>
<circle cx="180.0" cy="176.0" r="3" fill="#2ca02c"/>
<circle cx="191.3" cy="180.0" r="3" fill="#2ca02c"/>
<circle cx="180.0" cy="184.0" r="3" fill="#2ca02c"/>
<circle cx="172.0" cy="180.0" r="3" fill="#2ca02c"/>
<text x="350" y="56" text-anchor="end" font-size="12" fill="#2ca02c">■ ASIC</text>
</svg>
```

