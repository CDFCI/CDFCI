# CDFCI

[![CDFCI\_Test](https://github.com/CDFCI/CDFCI/actions/workflows/cdfci_test.yml/badge.svg?branch=master)](https://github.com/CDFCI/CDFCI/actions/workflows/cdfci_test.yml)

CDFCI（坐标下降全组态相互作用方法）是一个用于量子化学电子结构基态计算的现代高效求解器，基于 C++17 实现，支持大规模稀疏波函数压缩与高性能迭代求解。

English version: [README.md](../README.md)

---

## ✨ 算法简介

CDFCI 将全组态相互作用（FCI）本征值问题重写为一个无约束非凸优化问题，并使用带压缩策略的自适应坐标下降法进行求解。

核心特点：

* 基于 Slater 行列式的坐标方向更新
* 可控的压缩精度 (`z_threshold`)
* 面向内存的截断策略
* 支持 OpenMP 的并行实现（可选）
* 支持跨节点计算的 MPI 求解器（可选）

---

## 📄 引用文献

本软件包的主要论文为：

* **CDFCI 软件论文**：
  Y. Zhang, Z. Wang, J. Lu, Y. Li, [*DOI: 10.1145/3862630*, 2026](https://dl.acm.org/doi/10.1145/3862630)

具体算法相关论文包括：

* **CDFCI 算法提出**：
  Z. Wang, Y. Li, J. Lu, [*JCTC*, 15(6), 2019](https://pubs.acs.org/doi/10.1021/acs.jctc.9b00138)

* **最优轨道选择（OptOrbFCI）扩展**：
  Y. Li, J. Lu, [*JCTC*, 16(10), 2020](https://pubs.acs.org/doi/10.1021/acs.jctc.0c00613)

* **低激发态版本（xCDFCI）**
  Z. Wang, Z. Zhang, J. Lu, Y.Li, [*JCTC*, 19(21), 2023](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.3c00452)

* **多坐标并行版本（mCDFCI）**：
  Y. Zhang, W. Gao, Y. Li, [*JCTC*, 21(5), 2025](https://pubs.acs.org/doi/10.1021/acs.jctc.4c01530)

以及收敛性保障：

* **理论分析与收敛性证明**：
  Y. Li, J. Lu, Z. Wang, [*SIAM J. Sci. Comput.*, 41(4), 2019](https://doi.org/10.1137/18M1202505)

如果您使用了本软件包或者CDFCI算法，请引用相关文章。

---

## 🚀 快速开始

### 克隆并编译

```bash
git clone https://github.com/CDFCI/CDFCI.git
cd CDFCI
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

CMake 优先使用系统安装的 Eigen，未找到时会自动下载。
可执行文件将生成在 `build/bin` 目录下；OpenMP 版本仅在 OpenMP 可用时生成：

* `cdfci`：单线程主程序
* `cdfci_omp`：开启 OpenMP 的多线程版本
* `xcdfci`：计算激发态
* `xcdfci_omp`：开启 OpenMP 的激发态版本
* `optorbfci`：轨道旋转与压缩
* `cdfci_tools`：工具程序

也可以用 `cmake --build build --target cdfci` 等命令只生成指定程序。

主要构建选项：

* `CDFCI_ENABLE_OPENMP=ON|OFF`：在 OpenMP 可用时构建对应版本，默认 `ON`
* `CDFCI_ENABLE_MPI=ON|OFF`：构建 MPI 版本，需要可用的 MPI 实现，默认 `OFF`
* `CDFCI_BUILD_PYTHON=ON|OFF`：构建 `_cdfci` Python 扩展，默认 `OFF`
* `CDFCI_BUILD_BENCHMARKS=ON|OFF`：构建能量修正 benchmark 工具，默认 `OFF`
* `BUILD_TESTING=ON|OFF`：构建回归测试程序，默认 `ON`
* `CDFCI_ARCH_FLAGS="..."`：添加面向特定处理器架构的编译选项

发布相关常用目标：

* `ctest --test-dir build --output-on-failure`：运行回归测试
* `cmake --build build --target examples`：运行示例
* `cmake --install build --prefix /path`：安装程序

CMake 是正式支持并由 CI 验证的构建方式，旧 Makefile 仍供已有工作流使用。
`make test` / `make check` 仅运行旧有的积分和求解器回归测试，不覆盖完整 CTest
测试集。完整测试命令，以及可选 Python、MPI 和 benchmark 检查，见[测试说明](../test/README.md)。

### 编译要求

* 支持 C++17 的编译器（推荐 GCC ≥ 9 或 Clang ≥ 10）
* CMake 3.20 或更新版本
* 依赖库：Eigen3（系统未安装时由 CMake 自动下载）
* 可选依赖：OpenMP
* 可选依赖：MPI（仅 MPI 编译需要）

---

### MPI 编译与运行

标准发布二进制包不包含 MPI 支持。
需要 MPI 的用户应从源码编译 CDFCI。

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DCDFCI_ENABLE_MPI=ON
cmake --build build-mpi --target cdfci_mpi_serial cdfci_mpi --parallel
mpirun -n 2 build-mpi/bin/cdfci_mpi_serial /path/to/input.json
```

提供两个 MPI 构建目标：
`cdfci_mpi_serial` 每个 MPI 进程使用一个 CPU 线程，
`cdfci_mpi` 则在 OpenMP 可用时额外启用 OpenMP 并行。

MPI 输入采用与串行输入相同的 Hamiltonian 格式。
将 `solver.type` 设为 `mpi_cdfci`，并在 `solver.mpi_cdfci` 下指定相应参数。输入示例如下：

```json
{
  "hamiltonian": {
    "type": "molecule",
    "molecule": {"fcidump_path": "/path/to/FCIDUMP", "threshold": 0.0}
  },
  "solver": {
    "type": "mpi_cdfci",
    "mpi_cdfci": {
      "num_iterations": 2000,
      "report_interval": 2000,
      "num_coordinates": 4,
      "z_threshold": 0.0
    }
  }
}
```

仅使用一个 MPI 进程运行时，`mpi_cdfci` 使用相应的串行或 OpenMP 求解路径。

MPI 回归测试命令：
`ctest --test-dir build-mpi -L mpi --output-on-failure`。

---

## 📥 输入格式（JSON）

CDFCI 使用 JSON 配置文件控制计算。

```json
{
    "hamiltonian": {
        "type": "molecule",
        "molecule": {
            "fcidump_path": "/path/to/FCIDUMP",
            "threshold": 0.0
        }
    },
    "solver":{
        "type": "cdfci",
        "cdfci": {
            "num_iterations": 150000,
            "report_interval": 10000,
            "z_threshold": 0,
            "z_threshold_search": false
        }
    },
    "max_memory": 0.005
}
```

更多示例文件见 `examples/` 文件夹，完整的输入输出说明见[示例文档](../examples/README.md)。

---

## 🧪 测试用例

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

回归输入和参考能量位于 `regression_tests/`。默认测试还包括能量修正、检查点读写、
缓存及参数解析等检查；Python、MPI 和 benchmark 检查需要开启对应构建选项。

---

## 📊 复现论文结果

`examples/` 与 `papers/` 目录中包含所有用于复现实验的输入文件与脚本。需安装 [PySCF](https://github.com/pyscf/pyscf) 来生成 FCIDUMP 文件。

---

## 👥 作者信息

* 王喆（杜克大学数学系）
* [鲁剑锋](https://services.math.duke.edu/~jianfeng/)（杜克大学数学系）
* [李颖洲](http://yingzhouli.com/)（复旦大学数学科学学院）
* [张悦嘉](https://yuejiazhang.com/)（复旦大学数学科学学院）

---

## 🪙 致谢

本工作部分受以下项目及机构资助：国家自然科学基金项目 12271109 和 12526211，美国国家科学基金会（NSF）项目 DMS-1454939 和 DMS-2012286，上海市基础研究特区计划-复旦大学项目 21TQ1400100（22TQ017），青年教师科研创新能力支持项目 SRICSPYF-ZY2025159，复旦大学学敏高等研究院，以及复旦大学鲲鹏昇腾科教创新孵化中心。

---

## ⚖️ 开源协议

本项目遵循 BSD 3-Clause License，详见根目录下的 [LICENSE](../LICENSE) 文件。
