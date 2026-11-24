"""
256 PCU Mesh 生成测试 (轨道 E1)

验证:
  1. GeneratePCUTile  - 单 PCU 子模块生成
  2. GeneratePCUDispatcher - 256-slot 任务分发
  3. GeneratePCUResultCollector - 结果聚合
  4. GeneratePCUMesh - 顶层 mesh 集成
  5. generate_pcu_mesh_subsystem - 完整子系统
  6. generate_pcu_mesh_variants(N) - ×N 变体
  7. estimate_pcu_mesh_metrics - 资源估算
  8. Verilog 语法 (basic_check) - module/endmodule/timescale 配对
"""

import sys
import os
import re
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_domain.hdl.pcu_mesh_gen import (
    DEFAULT_MESH_W, DEFAULT_MESH_H, DEFAULT_TOTAL_PCU, SUBMESH_SIZE,
    GeneratePCUTile, GeneratePCUDispatcher, GeneratePCUResultCollector,
    GeneratePCUMesh, generate_pcu_mesh_subsystem, generate_pcu_mesh_variants,
    estimate_pcu_mesh_metrics,
)


# ─────────────────────────────────────────────────────────────────────
# 1. GeneratePCUTile 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUTile:
    def test_tile_basic(self):
        code = GeneratePCUTile().render()
        assert "module pcu_tile" in code
        assert "endmodule : pcu_tile" in code
        assert "`timescale 1ns/1ps" in code

    def test_tile_has_fsm(self):
        code = GeneratePCUTile().render()
        for state in ["S_IDLE", "S_FETCH", "S_EXEC", "S_WRITEBACK", "S_DONE"]:
            assert state in code, f"Missing FSM state: {state}"

    def test_tile_has_alu_ops(self):
        code = GeneratePCUTile().render()
        # 至少支持 ADD/SUB/MUL
        assert "5'd0" in code  # ADD
        assert "5'd1" in code  # SUB
        assert "5'd2" in code  # MUL

    def test_tile_params(self):
        code = GeneratePCUTile().render()
        assert "PCU_ID" in code
        assert "X_COORD" in code
        assert "Y_COORD" in code

    def test_tile_basic_check(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        code = GeneratePCUTile().render()
        ok, issues = VerilogGenerator.basic_check(code)
        assert ok, f"basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 2. GeneratePCUDispatcher 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUDispatcher:
    def test_dispatcher_default(self):
        code = GeneratePCUDispatcher().render()
        assert "module pcu_dispatcher" in code
        assert "task_valid_in" in code
        assert "task_target_pcu" in code

    def test_dispatcher_256_pcu(self):
        """默认 256 PCU, 端口应包含 pcu000_start ~ pcu255_start"""
        code = GeneratePCUDispatcher().render()
        assert "pcu000_start" in code
        assert "pcu255_start" in code
        # 应没有 pcu256 (越界)
        assert "pcu256_start" not in code

    def test_dispatcher_64_pcu(self):
        code = GeneratePCUDispatcher(n_pcu=64).render()
        assert "pcu000_start" in code
        assert "pcu063_start" in code
        assert "pcu064_start" not in code

    def test_dispatcher_basic_check(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        code = GeneratePCUDispatcher().render()
        ok, issues = VerilogGenerator.basic_check(code)
        assert ok, f"basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 3. GeneratePCUResultCollector 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUResultCollector:
    def test_collector_basic(self):
        code = GeneratePCUResultCollector().render()
        assert "module pcu_collector" in code
        assert "query_pcu_id" in code
        assert "query_result" in code
        assert "done_count" in code

    def test_collector_256_pcu(self):
        code = GeneratePCUResultCollector().render()
        assert "pcu000_done" in code
        assert "pcu255_done" in code

    def test_collector_aggregation(self):
        """done_count 聚合所有 PCU 的 done 信号"""
        code = GeneratePCUResultCollector().render()
        # 应有加法链
        assert "pcu000_done" in code
        assert "pcu255_done" in code
        # done_count 累加（注意：代码中实际是 done_count_r <= done_count_r + done_sum）
        assert "done_count_r <= done_count_r + done_sum" in code

    def test_collector_basic_check(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        code = GeneratePCUResultCollector().render()
        ok, issues = VerilogGenerator.basic_check(code)
        assert ok, f"basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 4. GeneratePCUMesh 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUMesh:
    def test_mesh_16x16(self):
        code = GeneratePCUMesh(mesh_w=16, mesh_h=16).render()
        assert "module pcu_mesh_top" in code
        assert "16×16 = 256" in code

    def test_mesh_8x8(self):
        code = GeneratePCUMesh(mesh_w=8, mesh_h=8).render()
        assert "8×8 = 64" in code

    def test_mesh_contains_256_pcu_instances(self):
        """顶层 mesh 应实例化 256 个 pcu_tile"""
        code = GeneratePCUMesh(mesh_w=16, mesh_h=16).render()
        # 匹配 u_pcuXXX 形式
        instances = re.findall(r'u_pcu\d{3}\s*\(', code)
        assert len(instances) == 256, f"Expected 256 PCU instances, got {len(instances)}"

    def test_mesh_includes_dispatcher_and_collector(self):
        code = GeneratePCUMesh().render()
        assert "pcu_dispatcher" in code
        assert "pcu_collector" in code

    def test_mesh_xy_coordinates(self):
        """PCU ID 应按 row-major 编码 (id = y*mesh_w + x)"""
        code = GeneratePCUMesh(mesh_w=16, mesh_h=16).render()
        # PCU 0: X=0 Y=0
        # PCU 15: X=15 Y=0
        # PCU 16: X=0 Y=1
        # PCU 255: X=15 Y=15
        assert "PCU_ID(8'd0)" in code   # u_pcu000
        assert "PCU_ID(8'd15)" in code  # u_pcu015
        assert "PCU_ID(8'd16)" in code  # u_pcu016
        assert "PCU_ID(8'd255)" in code # u_pcu255

    def test_mesh_submesh_power_gating(self):
        """16×16 应有 16 个 4×4 子网格"""
        code = GeneratePCUMesh(mesh_w=16, mesh_h=16).render()
        # 16 个 submesh_power_good[N]
        good_count = code.count("submesh_power_good[")
        assert good_count == 16, f"Expected 16 submesh power signals, got {good_count}"

    def test_mesh_basic_check(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        code = GeneratePCUMesh().render()
        ok, issues = VerilogGenerator.basic_check(code)
        assert ok, f"basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 5. generate_pcu_mesh_subsystem 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUMeshSubsystem:
    def test_subsystem_default(self):
        sub = generate_pcu_mesh_subsystem()
        assert "pcu_tile" in sub
        assert "pcu_dispatcher" in sub
        assert "pcu_collector" in sub
        assert "pcu_mesh_top" in sub

    def test_subsystem_all_valid_verilog(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        sub = generate_pcu_mesh_subsystem()
        for name, code in sub.items():
            ok, issues = VerilogGenerator.basic_check(code)
            assert ok, f"{name}: basic_check failed: {issues}"

    def test_subsystem_8x8(self):
        sub = generate_pcu_mesh_subsystem(mesh_w=8, mesh_h=8)
        assert "8×8 = 64" in sub["pcu_mesh_top"]

    def test_subsystem_references_correct(self):
        """mesh_top 应正确引用 dispatcher + collector"""
        sub = generate_pcu_mesh_subsystem()
        mesh = sub["pcu_mesh_top"]
        assert "u_dispatcher" in mesh
        assert "u_collector" in mesh


# ─────────────────────────────────────────────────────────────────────
# 6. generate_pcu_mesh_variants (×N) 测试
# ─────────────────────────────────────────────────────────────────────

class TestGeneratePCUMeshVariants:
    def test_variants_3(self):
        variants = generate_pcu_mesh_variants(3)
        # 每个变体: 4 modules + 1 manifest = 5 项
        assert len(variants) == 3 * 5, f"Expected 15 entries, got {len(variants)}"

    def test_variants_have_manifests(self):
        variants = generate_pcu_mesh_variants(3)
        manifests = [k for k in variants.keys() if k.startswith("__manifest_")]
        assert len(manifests) == 3

    def test_variants_configs(self):
        """variant 0: 8x8=64, variant 1: 16x16=256, variant 2: 32x32=1024"""
        variants = generate_pcu_mesh_variants(3)
        assert "8×8 = 64" in variants["__manifest_v0__"]
        assert "16×16 = 256" in variants["__manifest_v1__"]
        assert "32×32 = 1024" in variants["__manifest_v2__"]

    def test_variants_module_count_per_variant(self):
        """每个变体 4 个核心模块"""
        variants = generate_pcu_mesh_variants(2)
        for idx in range(2):
            keys = [k for k in variants.keys()
                    if k.startswith("pcu_") and f"_v{idx}_" in k]
            assert len(keys) == 4, f"variant {idx}: {len(keys)} modules"

    def test_variants_invalid_n(self):
        with pytest.raises(ValueError):
            generate_pcu_mesh_variants(0)
        with pytest.raises(ValueError):
            generate_pcu_mesh_variants(-1)

    def test_variants_all_valid_verilog(self):
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        variants = generate_pcu_mesh_variants(3)
        for name, code in variants.items():
            if name.startswith("__manifest_"):
                continue
            ok, issues = VerilogGenerator.basic_check(code)
            assert ok, f"{name}: basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 7. estimate_pcu_mesh_metrics 测试
# ─────────────────────────────────────────────────────────────────────

class TestEstimatePCUMeshMetrics:
    def test_metrics_256_pcu(self):
        m = estimate_pcu_mesh_metrics(mesh_w=16, mesh_h=16, pdk_name="GF_22FDX")
        assert m["n_pcu"] == 256
        assert m["total_lut"] == 256 * 280
        assert m["total_ff"] == 256 * 340
        assert m["total_bram_kb"] == 256 * 64
        assert m["total_dsp"] == 256 * 8
        assert m["pdk"] == "GF_22FDX"

    def test_metrics_64_pcu(self):
        m = estimate_pcu_mesh_metrics(mesh_w=8, mesh_h=8)
        assert m["n_pcu"] == 64
        assert m["total_lut"] == 64 * 280

    def test_metrics_freq_by_pdk(self):
        """不同 PDK 的目标频率"""
        gf = estimate_pcu_mesh_metrics(pdk_name="GF_22FDX")
        tsmc = estimate_pcu_mesh_metrics(pdk_name="TSMC_N5")
        aim = estimate_pcu_mesh_metrics(pdk_name="AIM_PHOTONIC")
        assert gf["freq_mhz"] < tsmc["freq_mhz"] < aim["freq_mhz"]

    def test_metrics_power_scales_with_freq(self):
        gf = estimate_pcu_mesh_metrics(pdk_name="GF_22FDX")
        tsmc = estimate_pcu_mesh_metrics(pdk_name="TSMC_N5")
        # 同样 PCU 数量, 更高频率 = 更高功耗
        assert tsmc["peak_power_w"] > gf["peak_power_w"]


# ─────────────────────────────────────────────────────────────────────
# 8. 集成检查
# ─────────────────────────────────────────────────────────────────────

class TestIntegration:
    def test_default_constants(self):
        assert DEFAULT_MESH_W == 16
        assert DEFAULT_MESH_H == 16
        assert DEFAULT_TOTAL_PCU == 256
        assert SUBMESH_SIZE == 4

    def test_default_submesh_count(self):
        """16×16 / 4×4 = 16 子网格"""
        n_sub = (DEFAULT_MESH_W // SUBMESH_SIZE) * (DEFAULT_MESH_H // SUBMESH_SIZE)
        assert n_sub == 16

    def test_module_in_package(self):
        """所有类应能从 wave_domain.hdl 包直接导入"""
        from wave_domain.hdl import (
            GeneratePCUTile, GeneratePCUDispatcher, GeneratePCUResultCollector,
            GeneratePCUMesh, generate_pcu_mesh_subsystem, generate_pcu_mesh_variants,
            estimate_pcu_mesh_metrics,
        )
        assert GeneratePCUTile is not None
        assert generate_pcu_mesh_subsystem is not None

    def test_full_pipeline(self):
        """端到端: 估算 → 生成 ×3 → 所有 verilog valid"""
        from wave_domain.hdl.verilog_gen import VerilogGenerator
        # 1. 估算
        m = estimate_pcu_mesh_metrics(16, 16, "GF_22FDX")
        assert m["n_pcu"] == 256
        # 2. 生成子系统
        sub = generate_pcu_mesh_subsystem()
        assert len(sub) == 4
        # 3. ×N 变体
        variants = generate_pcu_mesh_variants(3)
        assert len(variants) == 15
        # 4. 全部 verilog 通过 basic_check
        all_code = list(sub.values()) + [v for k, v in variants.items()
                                          if not k.startswith("__manifest_")]
        for code in all_code:
            ok, issues = VerilogGenerator.basic_check(code)
            assert ok, f"basic_check failed: {issues}"


# ─────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 70)
    print("  256 PCU Mesh Generation Tests")
    print("=" * 70)

    test_classes = [
        TestGeneratePCUTile,
        TestGeneratePCUDispatcher,
        TestGeneratePCUResultCollector,
        TestGeneratePCUMesh,
        TestGeneratePCUMeshSubsystem,
        TestGeneratePCUMeshVariants,
        TestEstimatePCUMeshMetrics,
        TestIntegration,
    ]

    total = 0
    passed = 0
    failed = 0

    for cls in test_classes:
        print(f"\n>>> {cls.__name__}")
        instance = cls()
        for method_name in dir(instance):
            if not method_name.startswith('test_'):
                continue
            method = getattr(instance, method_name)
            total += 1
            try:
                method()
                passed += 1
                print(f"  [PASS] {method_name}")
            except Exception as e:
                failed += 1
                print(f"  [FAIL] {method_name}: {e}")
                import traceback
                traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"  Total: {total} | Passed: {passed} | Failed: {failed}")
    print("=" * 70)
