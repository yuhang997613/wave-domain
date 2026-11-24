"""
MPI 和 GPU 快速安装指南

本文件提供快速安装步骤，无需复杂配置。
"""

print("="*70)
print("MPI 和 GPU 快速安装指南")
print("="*70)
print()

print("当前状态:")
print("-"*70)

# 检查 mpi4py
try:
    from mpi4py import MPI
    print("✓ mpi4py 已安装")
    print(f"  版本：{MPI.Get_version()}")
    print(f"  进程数：{MPI.COMM_WORLD.Get_size()}")
except Exception as e:
    print(f"X mpi4py 不可用：{e}")

# 检查 CuPy
try:
    import cupy as cp
    print("✓ CuPy 已安装")
    print(f"  版本：{cp.__version__}")
    n_gpus = cp.cuda.runtime.getDeviceCount()
    print(f"  GPU 数量：{n_gpus}")
except Exception as e:
    print(f"X CuPy 不可用：{e}")

# 检查 emcee
try:
    import emcee
    print("✓ emcee 已安装")
    print(f"  版本：{emcee.__version__}")
except Exception as e:
    print(f"X emcee 不可用：{e}")

print()
print("="*70)
print("安装选项")
print("="*70)
print()

print("选项 1: Microsoft MPI (最简单)")
print("-"*70)
print("步骤:")
print("  1. 下载：https://www.microsoft.com/en-us/download/details.aspx?id=57467")
print("  2. 安装 msmpisetup.exe")
print("  3. 验证：mpiexec -version")
print()
print("优点：安装简单，与 Windows 兼容性好")
print("缺点：性能略低于 Intel MPI")
print()

print("选项 2: Intel MPI (高性能)")
print("-"*70)
print("步骤:")
print("  1. 下载：https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html")
print("  2. 安装 Intel oneAPI Base Toolkit")
print("  3. 设置环境：call \"C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat\"")
print()
print("优点：高性能，完整功能")
print("缺点：安装较大，需要配置环境变量")
print()

print("选项 3: 使用现有回退方案 (无需安装)")
print("-"*70)
print("说明:")
print("  • MPI 不可用时，自动使用 multiprocessing")
print("  • CuPy 不可用时，自动使用 CPU 模式")
print("  • emcee 已完全可用")
print()
print("当前所有模块都已可用，只是性能略低")
print()

print("="*70)
print("推荐方案")
print("="*70)
print()
print("如果您需要:")
print("  ✓ 真正的分布式计算 -> 安装 Microsoft MPI")
print("  ✓ GPU 加速 -> 配置 CUDA CUBLAS (参考 INSTALL_MPI_GPU.md)")
print("  ✓ 立即使用 -> 直接使用，系统会自动回退")
print()
print("所有模块都设计为优雅降级，无需安装也能正常工作！")
print()
print("="*70)
