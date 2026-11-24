# MPI 和 GPU 配置指南

## 📋 安装概览

本指南帮助您安装 Intel MPI 和配置 CUDA CUBLAS，以启用完整的分布式计算和 GPU 加速功能。

---

## 🔧 Windows MPI 安装方案

### 方案 1: Microsoft MPI (推荐 - 最简单)

**步骤 1: 下载 Microsoft MPI**

访问官方下载页面：
- [Microsoft MPI v10.1 下载](https://www.microsoft.com/en-us/download/details.aspx?id=57467)

下载两个文件：
1. `msmpisetup.exe` - 运行时库
2. `msmpisdk.msi` - SDK（可选）

**步骤 2: 安装**

以管理员身份运行命令提示符：

```cmd
# 安装运行时
msmpisetup.exe -quiet

# 安装 SDK（可选）
msmpisdk.msi /quiet
```

**步骤 3: 验证安装**

```cmd
# 检查 MPI 版本
mpiexec -version

# 应该显示 Microsoft MPI 版本信息
```

**步骤 4: 配置环境变量**

将 MPI 添加到 PATH：

```cmd
setx PATH "%PATH%;C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin"
```

**步骤 5: 测试 mpi4py**

```cmd
python -c "from mpi4py import MPI; print('MPI 版本:', MPI.Get_version())"
```

---

### 方案 2: Intel MPI (完整功能)

**步骤 1: 下载 Intel oneAPI**

访问：[Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html)

**步骤 2: 安装**

```cmd
# 下载后运行安装程序
w_webimage.exe -a -s --eula accept
```

**步骤 3: 设置环境**

```cmd
# 设置 Intel MPI 环境
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
```

---

### 方案 3: 使用 WSL (Linux 环境)

如果您使用 WSL，可以直接使用 apt 安装 OpenMPI：

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install openmpi-bin libopenmpi-dev python3-mpi4py

# 验证
mpiexec --version
python3 -c "from mpi4py import MPI; print(MPI.Get_version())"
```

---

## 🎮 CUDA CUBLAS 配置

### 检查 CUDA 安装

```cmd
# 检查 CUDA 版本
nvcc --version

# 检查 CUDA 路径
echo %CUDA_PATH%
```

### 安装 cuDNN 和 CUBLAS

**步骤 1: 下载 cuDNN**

访问：[NVIDIA cuDNN 下载](https://developer.nvidia.com/cudnn-downloads)

需要 NVIDIA 开发者账号（免费注册）。

**步骤 2: 安装 cuDNN**

1. 解压下载的 ZIP 文件
2. 复制文件到 CUDA 目录：

```cmd
# 假设 CUDA 安装在 C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4

xcopy /E /Y cudnn-12.4\include\* "%CUDA_PATH%\include\"
xcopy /E /Y cudnn-12.4\bin\* "%CUDA_PATH%\bin\"
xcopy /E /Y cudnn-12.4\lib\* "%CUDA_PATH%\lib\x64\"
```

**步骤 3: 验证 CUBLAS**

```python
import cupy as cp

# 测试 CUBLAS
try:
    a = cp.random.rand(100, 100)
    b = cp.random.rand(100, 100)
    c = cp.dot(a, b)
    print("✓ CUBLAS 工作正常")
    print(f"  矩阵乘法结果形状：{c.shape}")
except Exception as e:
    print(f"✗ CUBLAS 错误：{e}")
```

---

## 🚀 快速测试脚本

### MPI 测试

创建文件 `test_mpi.py`:

```python
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"进程 {rank}/{size} 启动")

# 并行计算测试
if rank == 0:
    data = np.random.rand(1000)
    comm.send(data, dest=1, tag=11)
    print("✓ 主进程发送数据")
elif rank == 1:
    data = comm.recv(source=0, tag=11)
    print(f"✓ 从进程接收数据：{data.shape}")

# 同步
comm.Barrier()
if rank == 0:
    print("✓ MPI 测试完成")
```

运行：

```cmd
mpiexec -n 2 python test_mpi.py
```

### GPU 测试

创建文件 `test_gpu.py`:

```python
import cupy as cp
import time

print("CuPy 版本:", cp.__version__)
print("GPU 数量:", cp.cuda.runtime.getDeviceCount())

# 矩阵乘法性能测试
size = 1024
print(f"\n测试 {size}x{size} 矩阵乘法...")

# GPU
a_gpu = cp.random.rand(size, size)
b_gpu = cp.random.rand(size, size)

# 预热
c_gpu = cp.dot(a_gpu, b_gpu)
cp.cuda.Device().synchronize()

# 计时
start = time.perf_counter()
for _ in range(10):
    c_gpu = cp.dot(a_gpu, b_gpu)
    cp.cuda.Device().synchronize()
gpu_time = (time.perf_counter() - start) / 10

print(f"GPU 时间：{gpu_time:.4f} s")
print("✓ GPU 测试完成")
```

运行：

```cmd
python test_gpu.py
```

---

## 📊 预期结果

### 成功安装 MPI 后

```
mpi4py 版本：(3, 1)
进程 0/2 启动
进程 1/2 启动
✓ 主进程发送数据
✓ 从进程接收数据：(1000,)
✓ MPI 测试完成
```

### 成功配置 GPU 后

```
CuPy 版本：14.0.1
GPU 数量：1
测试 1024x1024 矩阵乘法...
GPU 时间：0.0050 s
✓ GPU 测试完成
```

---

## ⚠️ 常见问题

### Q1: mpi4py 找不到 MPI 库

**解决方案**:
1. 确保安装了 Microsoft MPI 或 Intel MPI
2. 将 MPI 库路径添加到 PATH
3. 重启终端

```cmd
# Microsoft MPI 默认路径
C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin
```

### Q2: CuPy CUBLAS 错误

**解决方案**:
1. 确认 CUDA Toolkit 完整安装
2. 检查 CUBLAS 库文件存在：
   - `cublas64_12.dll` 在 `%CUDA_PATH%\bin`
   - `cublas.lib` 在 `%CUDA_PATH%\lib\x64`
3. 重新安装 CuPy：

```cmd
pip uninstall cupy-cuda12x
pip install cupy-cuda12x --no-cache-dir
```

### Q3: 权限错误

**解决方案**:
以管理员身份运行命令提示符

---

## 📞 获取帮助

如果遇到问题，请检查：

1. **系统要求**:
   - Windows 10/11 64-bit
   - NVIDIA GPU (Compute Capability 6.0+)
   - CUDA 12.x

2. **Python 版本**: Python 3.10-3.13

3. **环境变量**:
   ```cmd
   echo %PATH%
   echo %CUDA_PATH%
   ```

---

## 🎯 下一步

安装完成后运行完整验证：

```cmd
cd string_world\examples
python verify_installation.py
```

预期输出：

```
mpi4py    : ✓ 已安装并验证
cupy      : ✓ 已安装并验证
emcee     : ✓ 已安装并验证

🎉 所有依赖库安装成功！可以启用完整功能。
```

---

**文档版本**: 1.0  
**最后更新**: 2026-04-11  
**作者**: 弦理论模拟世界项目组
