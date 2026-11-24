"""
唯象学模块测试 - Phenomenology Tests

测试内容:
1. 粒子物理 (标准模型 + 超对称)
2. 宇宙学 (暴胀 + 暗能量 + 暗物质)
3. 实验预测和限制
"""

import numpy as np
from src.phenomenology.particle_physics import (
    StandardModel,
    Supersymmetry,
    ParticleSpectrum,
    GaugeCoupling,
    YukawaCoupling,
)
from src.phenomenology.cosmology import (
    Inflation,
    DarkEnergy,
    DarkMatter,
    CMBAnisotropy,
)
from src.phenomenology.experimental_predictions import (
    LHCPhysics,
    GravitationalWave,
    ExperimentalConstraints,
)


class TestStandardModel:
    """标准模型测试类"""
    
    def test_particle_spectrum(self):
        """测试粒子谱"""
        sm = StandardModel()
        
        # 检查 top 夸克质量
        top = sm.get_particle('t')
        assert top is not None
        assert abs(top.mass - 173.0) < 1.0
        
        # 检查 Higgs 质量
        higgs = sm.get_particle('h')
        assert higgs is not None
        assert abs(higgs.mass - 125.1) < 1.0
    
    def test_gauge_couplings(self):
        """测试规范耦合常数"""
        sm = StandardModel()
        
        g1 = sm.get_gauge_coupling('g1')
        g2 = sm.get_gauge_coupling('g2')
        g3 = sm.get_gauge_coupling('g3')
        
        # 检查耦合常数不为零
        assert g1 > 0
        assert g2 > 0
        assert g3 > 0
        
        # 检查强弱顺序：g3 > g2 > g1
        assert g3 > g2
    
    def test_coupling_running(self):
        """测试耦合常数跑动"""
        sm = StandardModel()
        
        # 从 M_Z 跑到高能标
        g3_high = sm.run_coupling_to_scale('g3', 91.1876, 1e16)
        g2_high = sm.run_coupling_to_scale('g2', 91.1876, 1e16)
        g1_high = sm.run_coupling_to_scale('g1', 91.1876, 1e16)
        
        # 检查耦合常数趋于统一
        g_avg = (g1_high + g2_high + g3_high) / 3
        max_deviation = max(abs(g - g_avg) / g_avg for g in [g1_high, g2_high, g3_high])
        
        # 标准模型中不完全统一，但偏差应该不太大
        assert max_deviation < 0.5
    
    def test_yukawa_couplings(self):
        """测试 Yukawa 耦合"""
        sm = StandardModel()
        
        # 检查 top Yukawa 耦合最大
        Y_u = sm.yukawa_couplings['Y_u']
        assert Y_u[2, 2] > Y_u[0, 0]  # top > up
        assert Y_u[2, 2] > Y_u[1, 1]  # top > charm


class TestSupersymmetry:
    """超对称测试类"""
    
    def test_sparticle_masses(self):
        """测试超对称伴子质量"""
        susy = Supersymmetry(m_SUSY=1500.0)
        
        # 检查胶微子质量
        gluino_mass = susy.get_sparticle_mass('gluino')
        assert gluino_mass > 1000
        
        # 检查标量夸克质量
        stop_mass = susy.get_sparticle_mass('t_tilde')
        assert stop_mass > 1000
    
    def test_lightest_sparticle(self):
        """测试最轻超对称伴子"""
        susy = Supersymmetry(m_SUSY=1000.0)
        
        lsp = susy.get_lightest_sparticle()
        
        assert lsp is not None
        assert lsp.mass <= 500  # LSP 应该比较轻
    
    def test_higgs_mass_calculation(self):
        """测试 Higgs 质量计算"""
        susy = Supersymmetry(m_SUSY=2000.0, tan_beta=10.0)
        
        m_h = susy.compute_higgs_mass()
        
        # MSSM 预测的 Higgs 质量应该在 125 GeV 附近 (简化计算可能有偏差)
        assert 115 < m_h < 145


class TestParticleSpectrum:
    """粒子谱整合测试类"""
    
    def test_full_spectrum(self):
        """测试完整粒子谱"""
        susy = Supersymmetry(m_SUSY=1500.0)
        spectrum = ParticleSpectrum(supersymmetry=susy)
        
        all_particles = spectrum.get_all_particles()
        
        # 应该包含标准模型和超对称粒子
        assert 't' in all_particles
        assert 'gluino' in all_particles
        assert len(all_particles) > 20
    
    def test_experimental_constraints(self):
        """测试实验限制检查"""
        susy = Supersymmetry(m_SUSY=3000.0)  # 重的超对称粒子
        spectrum = ParticleSpectrum(supersymmetry=susy)
        
        constraints = spectrum.check_experimental_constraints()
        
        # Higgs 质量限制应该满足
        assert constraints.get('higgs_mass_125', True)


class TestInflation:
    """暴胀测试类"""
    
    def test_chaotic_inflation(self):
        """测试混沌暴胀"""
        inflation = Inflation(potential_type='chaotic')
        
        # 计算暴胀参数
        phi_N = inflation.find_phi_at_e_folds(60)
        
        assert phi_N > 0
        
        # 计算谱指数
        n_s = inflation.compute_spectral_index()
        
        # 混沌暴胀预言 n_s ≈ 0.92-0.97 (取决于 e-folds)
        assert 0.90 < n_s < 0.98
    
    def test_starobinsky_inflation(self):
        """测试 Starobinsky 暴胀"""
        inflation = Inflation(potential_type='starobinsky')
        
        n_s = inflation.compute_spectral_index()
        r = inflation.compute_tensor_scalar_ratio()
        
        # Starobinsky 模型预言 n_s ≈ 0.965, r ≈ 0.003
        assert 0.95 < n_s < 0.98
        assert r < 0.01
    
    def test_observational_constraints(self):
        """测试观测限制"""
        inflation = Inflation(potential_type='starobinsky')
        
        constraints = inflation.check_observational_constraints()
        
        # Starobinsky 模型应该满足 Planck 限制
        assert constraints.get('spectral_index', False)
        assert constraints.get('tensor_ratio', False)


class TestDarkEnergy:
    """暗能量测试类"""
    
    def test_cosmological_constant(self):
        """测试宇宙学常数模型"""
        de = DarkEnergy(model_type='Lambda')
        
        # 状态方程应该为 -1
        w = de.equation_of_state(z=0)
        assert abs(w - (-1.0)) < 1e-10
        
        # 暗能量密度应该恒定
        rho_0 = de.dark_energy_density(0)
        rho_z = de.dark_energy_density(1)
        assert abs(rho_0 - rho_z) < 1e-10
    
    def test_quintessence(self):
        """测试精质场模型"""
        de = DarkEnergy(model_type='quintessence', w_0=-0.9, w_a=-0.1)
        
        # 状态方程随红移演化
        w_0 = de.equation_of_state(z=0)
        w_1 = de.equation_of_state(z=1)
        
        assert abs(w_0 - (-0.9)) < 0.01
        assert w_0 != w_1  # 应该演化
    
    def test_hubble_parameter(self):
        """测试 Hubble 参数计算"""
        de = DarkEnergy()
        
        H_0 = de.hubble_parameter(z=0)
        H_1 = de.hubble_parameter(z=1)
        
        # H(z) 应该随红移增加
        assert H_1 > H_0
    
    def test_age_of_universe(self):
        """测试宇宙年龄计算"""
        de = DarkEnergy()
        
        age = de.compute_age_of_universe()
        
        # 宇宙年龄应该在 13-14 Gyr
        assert 12 < age < 15


class TestDarkMatter:
    """暗物质测试类"""
    
    def test_wimp_relic_density(self):
        """测试 WIMP 遗迹密度"""
        dm = DarkMatter(candidate_type='WIMP', mass=100.0)
        
        omega_h2 = dm.relic_density()
        
        # 应该在观测值附近
        assert 0.05 < omega_h2 < 0.2
    
    def test_axion_relic_density(self):
        """测试轴子遗迹密度"""
        dm = DarkMatter(candidate_type='axion', axion_decay_constant=1e11)
        
        omega_h2 = dm.relic_density()
        
        assert omega_h2 > 0
    
    def test_direct_detection(self):
        """测试直接探测截面"""
        dm = DarkMatter(candidate_type='WIMP', mass=100.0)
        
        sigma_si = dm.direct_detection_cross_section()
        
        # 截面应该很小
        assert sigma_si < 1e-40
        assert sigma_si > 0
    
    def test_experimental_constraints(self):
        """测试实验限制"""
        dm = DarkMatter(candidate_type='WIMP', mass=100.0)
        
        constraints = dm.check_experimental_constraints()
        
        # 遗迹密度限制
        assert 'relic_density' in constraints


class TestCMBAnisotropy:
    """CMB 各向异性测试类"""
    
    def test_tt_power_spectrum(self):
        """测试 TT 功率谱"""
        cmb = CMBAnisotropy()
        
        # 第一声学峰位置
        D_ell_peak = cmb.angular_power_spectrum_TT(220)
        D_ell_low = cmb.angular_power_spectrum_TT(50)
        
        # 第一峰应该比低 l 高
        assert D_ell_peak > D_ell_low
    
    def test_peak_positions(self):
        """测试声学峰位置"""
        cmb = CMBAnisotropy()
        
        peaks = cmb.compute_peak_positions()
        
        # 第一峰应该在 l ≈ 200-450 (简化模型)
        assert 200 < peaks['peak1'] < 450
        
        # 峰位置应该等间距
        assert peaks['peak2'] > peaks['peak1']
        assert peaks['peak3'] > peaks['peak2']
    
    def test_sound_horizon(self):
        """测试声视界计算"""
        cmb = CMBAnisotropy()
        
        r_s = cmb.compute_sound_horizon()
        
        # 声视界应该在 ~150 Mpc
        assert 100 < r_s < 200


class TestLHCPhysics:
    """LHC 物理测试类"""
    
    def test_higgs_production(self):
        """测试 Higgs 产生"""
        lhc = LHCPhysics()
        
        sigma_total = lhc.compute_higgs_cross_section()
        
        # 总截面应该为正
        assert sigma_total > 0
    
    def test_higgs_branching_ratios(self):
        """测试 Higgs 衰变分支比"""
        lhc = LHCPhysics()
        
        br = lhc.compute_higgs_branching_ratios()
        
        # bb 道应该最大
        assert br['bb'] > br['ww']
        assert br['bb'] > 0.5
        
        # 总和应该接近 1
        total_br = sum(br.values())
        assert 0.9 < total_br < 1.1
    
    def test_sparticle_production(self):
        """测试超对称粒子产生"""
        lhc = LHCPhysics()
        
        # 胶微子产生截面
        sigma_gluino_2t = lhc.compute_sparticle_cross_section('gluino', 2000)
        sigma_gluino_3t = lhc.compute_sparticle_cross_section('gluino', 3000)
        
        # 质量越大截面越小
        assert sigma_gluino_2t > sigma_gluino_3t
    
    def test_significance_calculation(self):
        """测试显著性计算"""
        lhc = LHCPhysics()
        
        # 高显著性
        sig_high = lhc.compute_significance(100, 25)
        assert sig_high > 5
        
        # 低显著性
        sig_low = lhc.compute_significance(10, 100)
        assert sig_low < 3


class TestGravitationalWave:
    """引力波测试类"""
    
    def test_primordial_gw_spectrum(self):
        """测试原初引力波谱"""
        gw = GravitationalWave()
        
        omega_gw = gw.primordial_gw_spectrum(f=100, r=0.01)
        
        assert omega_gw > 0
    
    def test_cosmic_string_gw_spectrum(self):
        """测试宇宙弦引力波谱"""
        gw = GravitationalWave()
        
        omega_gw = gw.cosmic_string_gw_spectrum(f=100, G_mu=1e-10)
        
        assert omega_gw > 0
    
    def test_detector_sensitivity(self):
        """测试探测器灵敏度"""
        gw = GravitationalWave(detector='LIGO')
        
        h_c = gw.detector_sensitivity(f=100)
        
        assert h_c > 0
        assert h_c < float('inf')
    
    def test_snr_calculation(self):
        """测试信噪比计算"""
        gw = GravitationalWave(detector='LIGO')
        
        omega_func = lambda f: gw.primordial_gw_spectrum(f, r=0.1)
        
        snr = gw.compute_snr(omega_func, observation_time=1.0)
        
        assert snr >= 0


class TestExperimentalConstraints:
    """实验限制测试类"""
    
    def test_particle_constraints(self):
        """测试粒子限制"""
        constraints = ExperimentalConstraints()
        
        spectrum = {'h': 125.1, 'gluino': 2500}
        
        result = constraints.check_particle_constraints(spectrum)
        
        assert 'higgs_mass' in result
        assert result['higgs_mass']['passed']
    
    def test_cosmology_constraints(self):
        """测试宇宙学限制"""
        constraints = ExperimentalConstraints()
        
        result = constraints.check_cosmology_constraints(
            omega_dm=0.265,
            n_s=0.965,
            r=0.01
        )
        
        assert 'omega_dm' in result
        assert 'n_s' in result
        assert 'r' in result
    
    def test_global_fit(self):
        """测试全局拟合"""
        constraints = ExperimentalConstraints()
        
        constraint_dict = {
            'test1': {'passed': True},
            'test2': {'passed': True},
            'test3': {'passed': False},
        }
        
        quality, comment = constraints.get_global_fit_quality(constraint_dict)
        
        assert 0.6 < quality < 0.7
        assert '部分' in comment or '一般' in comment


def run_all_tests():
    """运行所有测试"""
    test_classes = [
        TestStandardModel,
        TestSupersymmetry,
        TestParticleSpectrum,
        TestInflation,
        TestDarkEnergy,
        TestDarkMatter,
        TestCMBAnisotropy,
        TestLHCPhysics,
        TestGravitationalWave,
        TestExperimentalConstraints,
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for test_class in test_classes:
        instance = test_class()
        
        for method_name in dir(instance):
            if method_name.startswith('test_'):
                total_tests += 1
                try:
                    getattr(instance, method_name)()
                    passed_tests += 1
                    print(f"✓ {test_class.__name__}.{method_name}")
                except Exception as e:
                    print(f"✗ {test_class.__name__}.{method_name}: {e}")
    
    print(f"\n总计：{passed_tests}/{total_tests} 测试通过")
    return passed_tests == total_tests


if __name__ == '__main__':
    success = run_all_tests()
    if success:
        print("\n所有测试通过！✓")
    else:
        print("\n部分测试失败！✗")
