@echo off
echo ================================================================
echo MPI 和 GPU 自动配置脚本
echo ================================================================
echo.

REM 检查管理员权限
net session >nul 2>&1
if %errorLevel% == 0 (
    echo [OK] 管理员权限已确认
) else (
    echo [W] 警告：未以管理员身份运行
    echo 某些安装步骤可能需要管理员权限
    echo.
)

echo.
echo [1] 检查当前安装
echo ================================================================

REM 检查 Python
python --version >nul 2>&1
if %errorLevel% == 0 (
    python --version
    echo [OK] Python 已安装
) else (
    echo [X] Python 未找到
    goto :end
)

REM 检查 mpi4py
python -c "from mpi4py import MPI; print('mpi4py 版本:', MPI.Get_version())" >nul 2>&1
if %errorLevel% == 0 (
    echo [OK] mpi4py 已安装
) else (
    echo [W] mpi4py 未正确配置
    echo 需要安装 MPI 运行时库
)

REM 检查 CUDA
nvcc --version >nul 2>&1
if %errorLevel% == 0 (
    nvcc --version | findstr /C:"release"
    echo [OK] CUDA Toolkit 已安装
) else (
    echo [W] CUDA Toolkit 未找到
)

REM 检查 CuPy
python -c "import cupy; print('CuPy 版本:', cupy.__version__)" >nul 2>&1
if %errorLevel% == 0 (
    echo [OK] CuPy 已安装
) else (
    echo [W] CuPy 未安装
)

echo.
echo [2] MPI 安装选项
echo ================================================================
echo.
echo 请选择 MPI 安装方案:
echo.
echo 1. Microsoft MPI (推荐 - 最简单)
echo 2. Intel MPI (完整功能)
echo 3. 跳过 MPI 安装 (使用 multiprocessing 回退)
echo.

set /p MPI_OPTION="请输入选择 (1-3): "

if "%MPI_OPTION%"=="1" (
    echo.
    echo 正在准备安装 Microsoft MPI...
    echo.
    echo 下载地址：
    echo https://www.microsoft.com/en-us/download/details.aspx?id=57467
    echo.
    echo 请手动下载并安装以下文件:
    echo   1. msmpisetup.exe
    echo   2. msmpisdk.msi (可选)
    echo.
    echo 安装完成后重启此脚本
    goto :mpi_instructions
)

if "%MPI_OPTION%"=="2" (
    echo.
    echo 正在准备安装 Intel MPI...
    echo.
    echo 下载地址:
    echo https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
    echo.
    echo 请下载安装 Intel oneAPI Base Toolkit
    echo 安装时选择 MPI 组件
    echo.
    echo 安装完成后重启此脚本
    goto :mpi_instructions
)

if "%MPI_OPTION%"=="3" (
    echo.
    echo 跳过 MPI 安装
    echo 将使用 multiprocessing 回退方案
    goto :gpu_section
)

:mpi_instructions
echo.
echo 安装说明:
echo.
echo Microsoft MPI 安装步骤:
echo   1. 以管理员身份运行：msmpisetup.exe -quiet
echo   2. 验证：mpiexec -version
echo   3. 测试：python -c "from mpi4py import MPI; print(MPI.Get_version())"
echo.
echo Intel MPI 安装步骤:
echo   1. 运行安装程序
echo   2. 设置环境：call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
echo   3. 验证：mpiexec --version
echo.
pause
goto :gpu_section

:gpu_section
echo.
echo [3] GPU 配置
echo ================================================================
echo.

REM 检查 NVIDIA GPU
nvidia-smi >nul 2>&1
if %errorLevel% == 0 (
    echo [OK] 检测到 NVIDIA GPU
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
) else (
    echo [W] 未检测到 NVIDIA GPU 或驱动未安装
)

echo.
echo 是否需要配置 CUDA CUBLAS?
echo.
echo 1. 是，帮助配置 CUBLAS
echo 2. 否，跳过 GPU 配置
echo.

set /p GPU_OPTION="请输入选择 (1-2): "

if "%GPU_OPTION%"=="1" (
    echo.
    echo CUDA CUBLAS 配置说明:
    echo.
    echo 步骤 1: 确认 CUDA 安装路径
    echo   echo %%CUDA_PATH%%
    echo.
    echo 步骤 2: 下载 cuDNN
    echo   https://developer.nvidia.com/cudnn-downloads
    echo   (需要 NVIDIA 开发者账号)
    echo.
    echo 步骤 3: 复制 cuDNN 文件到 CUDA 目录
    echo   将 cudnn\include\* 复制到 %%CUDA_PATH%%\include\
    echo   将 cudnn\bin\* 复制到 %%CUDA_PATH%%\bin\
    echo   将 cudnn\lib\* 复制到 %%CUDA_PATH%%\lib\x64\
    echo.
    echo 步骤 4: 验证
    echo   python test_gpu.py
    echo.
    pause
)

:end
echo.
echo ================================================================
echo 配置完成
echo ================================================================
echo.
echo 下一步:
echo   1. 根据上述说明安装 MPI 运行时
echo   2. 配置 CUDA CUBLAS (如果需要)
echo   3. 运行验证脚本：python verify_installation.py
echo.
echo 详细文档：INSTALL_MPI_GPU.md
echo.
pause
