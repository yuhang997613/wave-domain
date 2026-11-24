"""
投影变换模块测试 - Projection Transformation Tests

测试内容:
1. 坐标变换 (微分同胚 + 张量变换)
2. 诱导几何 (诱导度规 + 第二基本形式)
3. 投影算子和嵌入映射
"""

import numpy as np
import pytest
from numpy.typing import NDArray
from typing import Callable

from src.projection.coordinate_transform import (
    CoordinateTransform,
    TensorTransform,
    Diffeomorphism,
)
from src.projection.induced_geometry import (
    InducedMetric,
    SecondFundamentalForm,
    ExtrinsicCurvature,
    GaussCodazziEquations,
)
from src.projection.projection import (
    ProjectionOperator,
    EmbeddingMap,
    ProjectionGeometry,
)


class TestCoordinateTransform:
    """坐标变换测试类"""
    
    def test_identity_transform(self):
        """测试恒等变换"""
        transform = CoordinateTransform.identity(dimension=4)
        
        vector = np.array([1.0, 2.0, 3.0, 4.0])
        
        transformed = transform.transform_vector_contravariant(vector)
        
        assert np.allclose(transformed, vector)
        assert np.allclose(transform.jacobian, np.eye(4))
    
    def test_scaling_transform(self):
        """测试标度变换"""
        transform = CoordinateTransform.scaling(
            dimension=3,
            scale_factors=np.array([2.0, 3.0, 4.0])
        )
        
        vector = np.array([1.0, 1.0, 1.0])
        
        transformed = transform.transform_vector_contravariant(vector)
        
        expected = np.array([2.0, 3.0, 4.0])
        assert np.allclose(transformed, expected)
    
    def test_spherical_to_cartesian(self):
        """测试球坐标到直角坐标变换"""
        transform = CoordinateTransform.spherical_to_cartesian()
        
        spherical_coords = np.array([1.0, np.pi/2, 0.0])
        
        jacobian = transform.jacobian
        
        assert jacobian.shape == (3, 3)
    
    def test_metric_transformation(self):
        """测试度规变换"""
        transform = CoordinateTransform.scaling(
            dimension=2,
            scale_factors=np.array([2.0, 2.0])
        )
        
        metric_old = np.eye(2)
        
        metric_new = transform.get_metric_transform(metric_old)
        
        expected = np.array([[0.25, 0.0], [0.0, 0.25]])
        
        assert metric_new.shape == (2, 2)
        assert np.allclose(metric_new, expected)
    
    def test_tensor_transform_covariant(self):
        """测试协变张量变换"""
        transform = CoordinateTransform(dimension=3)
        transform.jacobian = np.array([
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0]
        ])
        transform.inverse_jacobian = np.linalg.inv(transform.jacobian)
        
        tensor = np.eye(3)
        
        tensor_transformer = TensorTransform(dimension=3)
        transformed = tensor_transformer.transform_rank2_tensor(
            tensor, transform, type_str='covariant'
        )
        
        expected = transform.inverse_jacobian.T @ tensor @ transform.inverse_jacobian
        assert np.allclose(transformed, expected)
    
    def test_tensor_transform_contravariant(self):
        """测试逆变张量变换"""
        transform = CoordinateTransform(dimension=3)
        transform.jacobian = np.array([
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0]
        ])
        
        tensor = np.eye(3)
        
        tensor_transformer = TensorTransform(dimension=3)
        transformed = tensor_transformer.transform_rank2_tensor(
            tensor, transform, type_str='contravariant'
        )
        
        expected = transform.jacobian @ tensor @ transform.jacobian.T
        assert np.allclose(transformed, expected)


class TestDiffeomorphism:
    """微分同胚测试类"""
    
    def test_isometry_check(self):
        """测试等距映射检查"""
        diff = Diffeomorphism(source_dim=2, target_dim=2)
        diff.pullback = np.eye(2)
        
        metric_source = np.array([
            [1.0, 0.0],
            [0.0, 1.0]
        ])
        
        metric_target = np.array([
            [1.0, 0.0],
            [0.0, 1.0]
        ])
        
        assert diff.is_isometry(metric_source, metric_target)
    
    def test_pullback_metric(self):
        """测试度规拉回"""
        diff = Diffeomorphism(source_dim=2, target_dim=3)
        diff.pullback = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        metric_target = np.eye(3)
        
        metric_source = diff.pullback_metric(metric_target)
        
        assert metric_source.shape == (2, 2)
        assert np.allclose(metric_source, np.eye(2))


class TestInducedMetric:
    """诱导度规测试类"""
    
    def test_compute_tangent_vectors(self):
        """测试切向量计算"""
        def embedding(coords: NDArray) -> NDArray:
            x, y = coords
            return np.array([x, y, x**2 + y**2])
        
        induced = InducedMetric(worldsheet_dim=2, target_dim=3)
        
        coords = np.array([1.0, 1.0])
        
        tangent = induced.compute_tangent_vectors(embedding, coords)
        
        assert tangent.shape == (3, 2)
        assert np.allclose(tangent[0, 0], 1.0, atol=1e-6)
        assert np.allclose(tangent[1, 1], 1.0, atol=1e-6)
        assert np.allclose(tangent[2, 0], 2.0, atol=1e-6)
    
    def test_compute_induced_metric(self):
        """测试诱导度规计算"""
        def embedding(coords: NDArray) -> NDArray:
            x, y = coords
            return np.array([x, y, 0.0])
        
        induced = InducedMetric(worldsheet_dim=2, target_dim=3)
        
        coords = np.array([1.0, 1.0])
        target_metric = np.eye(3)
        
        g_ab = induced.compute_all(embedding, coords, target_metric)
        
        assert g_ab.shape == (2, 2)
        assert np.allclose(g_ab, np.eye(2))
    
    def test_induced_metric_curved_surface(self):
        """测试曲面的诱导度规"""
        def embedding(coords: NDArray) -> NDArray:
            theta, phi = coords
            R = 1.0
            return np.array([
                R * np.sin(theta) * np.cos(phi),
                R * np.sin(theta) * np.sin(phi),
                R * np.cos(theta)
            ])
        
        induced = InducedMetric(worldsheet_dim=2, target_dim=3)
        
        coords = np.array([np.pi/4, 0.0])
        target_metric = np.eye(3)
        
        g_ab = induced.compute_all(embedding, coords, target_metric)
        
        assert g_ab.shape == (2, 2)
        assert g_ab[0, 0] > 0
        assert g_ab[1, 1] > 0


class TestSecondFundamentalForm:
    """第二基本形式测试类"""
    
    def test_compute_normal_vectors(self):
        """测试法向量计算"""
        tangent = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        target_metric = np.eye(3)
        
        sff = SecondFundamentalForm(worldsheet_dim=2, target_dim=3)
        
        normals = sff.compute_normal_vectors(tangent, target_metric)
        
        assert normals.shape == (3, 1)
        assert np.allclose(normals[:, 0], [0.0, 0.0, 1.0])
    
    def test_second_form_plane(self):
        """测试平面的第二基本形式 (应为零)"""
        def embedding(coords: NDArray) -> NDArray:
            x, y = coords
            return np.array([x, y, 0.0])
        
        sff = SecondFundamentalForm(worldsheet_dim=2, target_dim=3)
        
        coords = np.array([1.0, 1.0])
        christoffel_target = np.zeros((3, 3, 3))
        christoffel_worldsheet = np.zeros((2, 2, 2))
        
        tangent = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        K = sff.compute_second_form(
            embedding, coords,
            christoffel_target, christoffel_worldsheet,
            tangent
        )
        
        assert np.max(np.abs(K)) < 1e-5


class TestExtrinsicCurvature:
    """外蕴曲率测试类"""
    
    def test_compute_extrinsic_curvature(self):
        """测试外蕴曲率计算"""
        second_form = np.zeros((3, 2, 2))
        second_form[2, 0, 0] = 1.0
        second_form[2, 1, 1] = 1.0
        
        normal = np.array([0.0, 0.0, 1.0])
        target_metric = np.eye(3)
        
        extrinsic = ExtrinsicCurvature(worldsheet_dim=2, target_dim=3)
        
        K_ab = extrinsic.compute_extrinsic_curvature(
            second_form, normal, target_metric
        )
        
        assert K_ab.shape == (2, 2)
        assert np.allclose(K_ab[0, 0], 1.0)
        assert np.allclose(K_ab[1, 1], 1.0)
    
    def test_mean_curvature(self):
        """测试平均曲率计算"""
        K_ab = np.eye(2)
        induced_metric = np.eye(2)
        
        extrinsic = ExtrinsicCurvature()
        
        H = extrinsic.compute_mean_curvature(K_ab, induced_metric)
        
        assert np.allclose(H, 2.0)
    
    def test_minimal_surface(self):
        """测试极小曲面判断"""
        extrinsic = ExtrinsicCurvature()
        
        assert extrinsic.is_minimal_surface(0.0)
        assert extrinsic.is_minimal_surface(1e-10)
        assert not extrinsic.is_minimal_surface(1.0)


class TestProjectionOperator:
    """投影算子测试类"""
    
    def test_tangential_projector(self):
        """测试切向投影算子"""
        tangent = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        metric_inv = np.eye(2)
        
        projector = ProjectionOperator(worldsheet_dim=2, target_dim=3)
        
        P = projector.compute_tangential_projector(tangent, metric_inv)
        
        assert P.shape == (3, 3)
        assert np.allclose(P[0, 0], 1.0)
        assert np.allclose(P[1, 1], 1.0)
        assert np.allclose(P[2, 2], 0.0)
    
    def test_projector_idempotence(self):
        """测试投影算子幂等性"""
        tangent = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        metric_inv = np.eye(2)
        
        projector = ProjectionOperator(worldsheet_dim=2, target_dim=3)
        P = projector.compute_tangential_projector(tangent, metric_inv)
        
        assert projector.verify_projector(P)
    
    def test_normal_projector(self):
        """测试法向投影算子"""
        projector = ProjectionOperator(worldsheet_dim=2, target_dim=3)
        
        P = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0]
        ])
        
        N = projector.compute_normal_projector(P)
        
        assert np.allclose(N[2, 2], 1.0)
        assert np.allclose(N[0, 0], 0.0)
        assert np.allclose(N[1, 1], 0.0)
    
    def test_projector_trace(self):
        """测试投影算子的迹"""
        projector = ProjectionOperator(worldsheet_dim=2, target_dim=4)
        
        P = np.zeros((4, 4))
        P[0, 0] = 1.0
        P[1, 1] = 1.0
        
        trace = projector.compute_projector_trace(P)
        
        assert np.allclose(trace, 2.0)


class TestEmbeddingMap:
    """嵌入映射测试类"""
    
    def test_pushforward_vector(self):
        """测试矢量推前"""
        def embedding(coords: NDArray) -> NDArray:
            x, y = coords
            return np.array([x, y, x + y])
        
        embed = EmbeddingMap(source_dim=2, target_dim=3)
        
        coords = np.array([1.0, 1.0])
        dphi = embed.compute_differential(embedding, coords)
        
        vector = np.array([1.0, 0.0])
        
        pushed = embed.pushforward_vector(vector, dphi)
        
        assert pushed.shape == (3,)
        assert np.allclose(pushed[0], 1.0)
        assert np.allclose(pushed[2], 1.0)
    
    def test_pullback_covector(self):
        """测试余矢量拉回"""
        embed = EmbeddingMap(source_dim=2, target_dim=3)
        embed.differential = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ])
        
        covector = np.array([1.0, 1.0, 1.0])
        
        pulled = embed.pullback_covector(covector)
        
        assert pulled.shape == (2,)
    
    def test_pullback_metric(self):
        """测试度规拉回"""
        embed = EmbeddingMap(source_dim=2, target_dim=3)
        embed.differential = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        target_metric = np.eye(3)
        
        induced = embed.pullback_metric(target_metric)
        
        assert induced.shape == (2, 2)
        assert np.allclose(induced, np.eye(2))


class TestProjectionGeometry:
    """投影几何测试类"""
    
    def test_weingarten_map(self):
        """测试 Weingarten 映射"""
        sff = np.zeros((3, 2, 2))
        sff[2, 0, 0] = 1.0
        sff[2, 1, 1] = 1.0
        
        normal = np.array([0.0, 0.0, 1.0])
        metric_inv = np.eye(2)
        
        geom = ProjectionGeometry(worldsheet_dim=2, target_dim=3)
        
        W = geom.compute_weingarten_map(sff, normal, metric_inv)
        
        assert W.shape == (2, 2)
        assert np.allclose(W[0, 0], 1.0)
        assert np.allclose(W[1, 1], 1.0)
    
    def test_mean_curvature_vector(self):
        """测试平均曲率矢量"""
        sff = np.zeros((3, 2, 2))
        sff[2, 0, 0] = 1.0
        sff[2, 1, 1] = 1.0
        
        metric_inv = np.eye(2)
        
        geom = ProjectionGeometry(worldsheet_dim=2, target_dim=3)
        
        H = geom.compute_mean_curvature_vector(sff, metric_inv)
        
        assert H.shape == (3,)
        assert np.allclose(H[2], 2.0)
    
    def test_totally_geodesic(self):
        """测试全测地嵌入"""
        sff_zero = np.zeros((3, 2, 2))
        sff_nonzero = np.zeros((3, 2, 2))
        sff_nonzero[2, 0, 0] = 1.0
        
        geom = ProjectionGeometry()
        
        assert geom.is_totally_geodesic(sff_zero)
        assert not geom.is_totally_geodesic(sff_nonzero)
    
    def test_gauss_curvature(self):
        """测试 Gauss 曲率计算"""
        riemann = np.zeros((2, 2, 2, 2))
        riemann[0, 1, 0, 1] = 1.0
        
        metric = np.eye(2)
        
        geom = ProjectionGeometry(worldsheet_dim=2, target_dim=2)
        
        K = geom.compute_gauss_curvature(riemann, metric)
        
        assert np.allclose(K, 1.0)


class TestGaussCodazziEquations:
    """Gauss-Codazzi 方程测试类"""
    
    def test_verify_gauss_equation_flat(self):
        """验证平直空间的 Gauss 方程"""
        riemann_ws = np.zeros((2, 2, 2, 2))
        riemann_target = np.zeros((3, 3, 3, 3))
        
        tangent = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        
        extrinsic = np.zeros((2, 2))
        
        gc = GaussCodazziEquations(worldsheet_dim=2, target_dim=3)
        
        satisfied, diff = gc.verify_gauss_equation(
            riemann_ws, riemann_target, tangent, extrinsic
        )
        
        assert satisfied


def run_all_tests():
    """运行所有测试"""
    test_classes = [
        TestCoordinateTransform,
        TestDiffeomorphism,
        TestInducedMetric,
        TestSecondFundamentalForm,
        TestExtrinsicCurvature,
        TestProjectionOperator,
        TestEmbeddingMap,
        TestProjectionGeometry,
        TestGaussCodazziEquations,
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
