
# CDFCI Energy Correction

> **核心思想：** 利用 CDFCI 迭代过程中已经维护的 $Hc$，同时估计波函数支撑集内部的未收敛误差和支撑集外部的截断误差，无需重新构造 $Hc$，也不改变原有求解过程。

## 1. Energy Estimates

设当前波函数系数为 $c$，存储的 $b\approx Hc$，当前 Rayleigh quotient 为

$$
E=\frac{c^Tb}{c^Tc}.
$$

根据波函数系数是否为零，将 determinant space 划分为 internal space 和 external space。

```mermaid
flowchart TB
    subgraph Full["Full determinant space"]
        subgraph Stored["Stored wavefunction table"]
            I["Internal space<br/>cᵢ ≠ 0<br/>Olsen correction"]
            X["External space<br/>cᵢ = 0<br/>External PT2"]
        end
        U["Unstored determinants"]
    end
    style I fill:#e5ebf7,stroke:#647fba,color:#18243d
    style X fill:#dff2e9,stroke:#29966f,color:#193f32
```

### External PT2

估计由于 determinant space 截断产生的能量误差：

$$
\Delta E_{\mathrm{PT2}}
=\frac{1}{c^Tc}
\sum_{c_i=0}\frac{b_i^2}{E-H_{ii}}.
$$

当 `z_threshold` 非零时，PT2 使用压缩后的 $Hc$，因此属于 stored-space approximation，而非完整 external space 上的精确 PT2。

### Internal Olsen Correction

估计当前 internal space 内波函数尚未充分收敛所产生的能量误差，通过将对角残差修正投影至与 $c$ 正交的空间实现。

固定使用 Hamiltonian 对应的 HF determinant 作为 pivot，即使用户自定义初始 determinant，也不改变 pivot，无需搜索最大系数。

最终修正能量为

$$
E_{\mathrm{corrected}}
=E+\Delta E_{\mathrm{PT2}}
+\Delta E_{\mathrm{Olsen}}.
$$

CDFCI 不要求每次扩充 variational space 后都充分求解子空间本征值问题，因此同时考虑 internal error 和 external error 具有明确的方法动机。

两种修正均直接读取已存储的 $\{c,b,H_{ii}\}$，仅用于修正能量，不修正波函数。

## 2. Configuration and Results

在 `solver.cdfci` 或 `solver.mpi_cdfci` 下设置：

```json
"energy_correction": {
    "external": true,
    "internal": true,
    "store_history": false
}
```

| Parameter | Default | Description |
| --- | --- | --- |
| `external` | `false` | 启用 external PT2 |
| `internal` | `false` | 启用 internal Olsen，要求 external 已启用 |
| `store_history` | `false` | 保存修正历史 |

能量修正在常规 report points 和求解结束时执行。

| Result | Description |
| --- | --- |
| `Result.energy` | 原有 variational energy |
| `Result.energy_correction` | 最终能量修正结果 |
| `Result.energy_correction_history` | 可选的修正历史 |
| `corrected_energy` | 加入修正项后的能量 |
| `internal_residual_norm` | 启用 internal PT 时提供 |

### Numerical Precision and Validity

- PT2 计算及并行归约采用 double precision。
- 求解器的全局 norm 和 energy dot product 保留扩展精度。
- 能量分母不做正则化。
- 缺失的诊断值在 C++ 中为 `NaN`，在 benchmark JSON 中为 `null`。

| Status | Valid | Meaning |
| --- | --- | --- |
| `unchecked` | `true` | 计算结果有限 |
| `non_finite` | `false` | 计算结果非有限 |

`valid=true` 仅表示结果通过有限性检查，不代表修正结果准确，也不构成误差界。

## 3. Wavefunction Storage

通过编译期模板参数 `CACHE_HII` 控制每个 determinant 对应的 value：

```cpp
WaveFunction<Container, 1, CACHE_HII>
```

```mermaid
flowchart LR
    subgraph Raw["Raw CDFCI · 16 B"]
        C1["c · 8 B"] --- B1["b · 8 B"]
    end
    subgraph Correction["Energy correction · 24 B"]
        C2["c · 8 B"] --- B2["b · 8 B"] --- H["Hᵢᵢ · 8 B"]
    end
    style C1 fill:#e5ebf7,stroke:#647fba,color:#18243d
    style B1 fill:#e5ebf7,stroke:#647fba,color:#18243d
    style C2 fill:#e5ebf7,stroke:#647fba,color:#18243d
    style B2 fill:#e5ebf7,stroke:#647fba,color:#18243d
    style H fill:#dff2e9,stroke:#29966f,color:#193f32
```

| Mode | Record | Payload |
| --- | --- | ---: |
| `CACHE_HII=false` | `{c, b}` | 16 B |
| `CACHE_HII=true` | `{c, b, H_ii}` | 24 B |


### Diagonal Caching

已有 determinant 直接复用缓存的 $H_{ii}$。

对于通过 single/double excitation 生成的新 molecular determinant，利用源 determinant 的对角元及 excitation 引起的差值计算新的对角元。

```mermaid
flowchart TD
    A["Determinant"] --> B{"Diagonal cached?"}
    B -->|Yes| C["Reuse cached Hᵢᵢ"]
    B -->|No| D{"Single/double excitation<br/>from a source determinant?"}
    D -->|Yes| E["Incremental calculation<br/>O(Nₑ)"]
    D -->|No| F["Full diagonal calculation<br/>O(Nₑ²)"]
    E --> G["Store Hᵢᵢ"]
    F --> G
    style E fill:#dff2e9,stroke:#29966f,color:#193f32
```

对于适用的 molecular determinants，单次对角元计算复杂度由

$$
O(N_e^2)\longrightarrow O(N_e)
$$

其中 $N_e$ 为电子数。若源 determinant 的对角元未缓存，则先直接计算源对角元。

每次能量修正的遍历复杂度为

$$
O(M_{\mathrm{stored}}),
$$

其中 $M_{\mathrm{stored}}$ 为主表中已存储的 determinant 数量，不包括可能需要的缓存初始化开销。

## 4. Parallel Implementation

### OpenMP

将 wavefunction table 划分为固定 chunks，各线程独立计算局部和，再按照固定顺序归约。

固定分块与归约顺序保证对于同一张 wavefunction table，不同线程数下的修正结果具有可复现性。

### MPI

每个 determinant 仅存储于一个 rank。所有 rank 使用同步后的全局 norm 和 Rayleigh energy。

```mermaid
flowchart TD
    A["Distributed wavefunction"] --> R0["Rank 0"]
    A --> R1["Rank 1"]
    A --> RN["Rank N"]

    R0 --> S0["Local correction sums"]
    R1 --> S1["Local correction sums"]
    RN --> SN["Local correction sums"]

    HF["HF determinant owner"] -.->|"Olsen only: broadcast c_HF, b_HF"| S0
    HF -.-> S1
    HF -.-> SN

    S0 --> AR["MPI_Allreduce"]
    S1 --> AR
    SN --> AR

    AR --> O["Correction results on all ranks"]
    O --> IO["Reporting on I/O rank"]

    style AR fill:#e5ebf7,stroke:#647fba,color:#18243d
    style O fill:#dff2e9,stroke:#29966f,color:#193f32
```

### Parallelization Summary

| | OpenMP | MPI |
| --- | --- | --- |
| 数据遍历 | 固定 chunks | Rank-local table |
| PT2 | 局部求和与归约 | 一次 Allreduce |
| Olsen | 局部求和与归约 | Broadcast + Allreduce |
| Pivot 搜索 | 不需要 | 不需要 |
| 对角元初始化 | 创建及加载时 | Report points 补全 |

MPI 每次修正的通信数据量不随 determinant 数量增长，但实际通信耗时仍取决于 rank 数量和网络环境。

## 5. Configuration Migration

旧版顶层 `perturbation` 接口和最终 $Hc$ 重构流程已删除。

```mermaid
flowchart LR
    subgraph Old["Legacy implementation"]
        A["CDFCI solve"] --> B["Final Hc reconstruction"]
        B --> C["Perturbation correction"]
    end
    subgraph New["Current implementation"]
        D["CDFCI solve"] --> E["Stored c, Hc, Hᵢᵢ"]
        E --> F["Periodic PT2 / Olsen"]
        E --> G["Final correction"]
    end
    style F fill:#dff2e9,stroke:#29966f,color:#193f32
    style G fill:#dff2e9,stroke:#29966f,color:#193f32
```

新版配置：

```text
solver.cdfci.energy_correction.external = true
```

或：

```text
solver.mpi_cdfci.energy_correction.external = true
```

| Legacy | Current |
| --- | --- |
| `perturbation` | `energy_correction` |
| `final_perturbation` | `Result.energy_correction` |
| Final Hc reconstruction | Direct stored-Hc evaluation |
| Separate reconstruction threshold | Solver `z_threshold` |

旧版顶层配置会触发错误，并提供迁移提示。

## 6. Wavefunction Save/Load

Serial/OpenMP 保留原有波函数读写接口：

- `save_configuration`
- `save_configuration_location`
- `load_configuration`
- `load_configuration_location`

Checkpoint 保持原有 `{c, Hc}` record format 和 footer，不保存缓存的 $H_{ii}$，加载时重新构建。

### Energy Shift Compatibility

若求解器使用 automatic energy shift：

$$
H'=H-\sigma I,
$$

则对应的

$$
b'=H'c=Hc-\sigma c.
$$

保存时将 $Hc$ 及其 dot product 恢复至原始 Hamiltonian 的能量原点；加载时再与当前 Hamiltonian 的能量平移对齐。

```mermaid
flowchart LR
    A["Solver state<br/>Shifted Hc"] --> B["Undo energy shift"]
    B --> C["Checkpoint<br/>Original energy origin"]
    C --> D["Apply current shift"]
    D --> E["Resumed solver state"]
    style C fill:#dff2e9,stroke:#29966f,color:#193f32
```

加载时直接恢复文件中的 $c$ 和 $b$，保留压缩误差，不重新计算 $Hc$。启用能量修正时只补建 $H_{ii}$ 缓存。
旧配置中的 `recalculate_z_on_load: false` 会被忽略并移除；若设为 `true` 则报错。
旧版 checkpoint 若在自动平移后生成且能量原点不明，请勿直接续算；文件中没有足够的信息来自动纠正平移。

恢复操作仅恢复波函数，不包含坐标候选和收敛历史。

### Current Limitations

| Feature | Serial/OpenMP | MPI |
| --- | --- | --- |
| Single-state correction | Supported | Supported |
| Multi-state correction | Unsupported | Unsupported |
| Wavefunction save/load | Supported | Unsupported |
| RDM | Supported | Unsupported |

单态 `Result.converged` 使用变分能量和已存储的全部 X、Z 行计算归一化 Ritz 残差
`||z - E x||₂ / ||x||₂`，包括只有 Z 非零的行。PT2 和 Olsen 修正不参与判定。
压缩 Z 时残差可能偏低。`Result.state_residuals[0]` 与 Olsen 的内部残差含义不同。

## 7. Validation and Benchmark

### Tests

CTest 覆盖以下内容：

- 通过独立约束矩阵求解验证修正公式。
- Two-/three-column record layout。
- Checkpoint 文件兼容性。
- 启用修正前后的 variational trajectory。
- 当前 Rayleigh energy 分母。
- 固定 HF pivot。
- Rank-partitioned reductions。
- 小系统收敛性。

MPI integration tests 覆盖 1、2、4 ranks，以及 PT2-only、Olsen 和 hybrid MPI/OpenMP。

### Benchmark Configuration

通过 CMake 启用 benchmark：

```bash
-DCDFCI_BUILD_BENCHMARKS=ON
```

JSON/JSONL 输出采用 `schema_version=2`。

| Benchmark mode | Actual calculation |
| --- | --- |
| Raw | No correction |
| `ip-only` | External PT2 |
| `olsen-only` | External PT2 + Internal Olsen |

Raw 与 correction runs 分别使用 16 B 和 24 B records，与正常程序的 dispatch 一致。

计时不包含 FCIDUMP loading，但包含 solver allocation。配对实验保持相同的 history 设置。

### Benchmark Metrics

| Field | Meaning |
| --- | --- |
| `wall_seconds` | 总求解时间，包含 reporting |
| `compute_seconds` | 总求解时间减去 benchmark report handling |
| `reporting_seconds` | Report handling 总耗时，包含 JSON serialization 和 flush |
| `correction_seconds` | 修正计算及初始 diagonal-cache filling 耗时 |
| `nonzero_coefficients` | 非零 c 的行数 |
| `nonzero_hc_entries` | 非零存储 Hc 的行数 |
| `stored_entries` | 主表中的总行数 |
| `coefficient_bytes_per_entry` | Record payload，不含 key、容量冗余和 allocator overhead |

配对 trajectory 同时记录 raw/corrected wall times 和 compute times。

```mermaid
flowchart TD
    W["Wall time"] --> C["Compute time"]
    W --> R["Reporting time"]
    C --> U["Coordinate updates<br/>and selection"]
    C --> D["Diagonal maintenance"]
    C --> P["Correction evaluations<br/>and initial cache filling"]
    style P fill:#dff2e9,stroke:#29966f,color:#193f32
    style D fill:#fff0d6,stroke:#c58b35,color:#59401a
```

修正时间占比定义为

$$
f_{\mathrm{correction}}
=\frac{T_{\mathrm{correction}}}
{T_{\mathrm{compute}}}.
$$

对应输出：

- `interval_correction_fraction`
- `cumulative_correction_fraction`

需要注意，该比例不包含坐标更新期间维护对角元的开销。

因此，衡量启用 energy correction 的整体性能影响，应比较 paired compute times：

$$
\mathrm{Overhead}
=\frac{
T_{\mathrm{corrected}}-T_{\mathrm{raw}}
}{
T_{\mathrm{raw}}
}.
$$

而不能只看 `correction_seconds`。

### Summary

CDFCI energy correction 的核心并不是简单增加一个 PT2 功能，而是将 internal 和 external energy correction 统一建立在 CDFCI 已维护的残差信息上，使求解器能够在迭代过程中低成本地估计两类能量误差。

这种设计充分利用了 CDFCI 持续维护 $Hc$ 的算法特点，为研究不完全收敛波函数的能量修正及能量外推提供了基础。
