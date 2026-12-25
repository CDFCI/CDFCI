
# MPI CDFCI Implementation

本文介绍 MPI CDFCI 的数据分布、迭代流程、通信机制和并行更新策略，对应 PR #18 合并后的实现（`develop: 2a99deff`, 2026-11-29）。

> **核心思想：** 通过 hash-based ownership 分布式存储波函数，利用 MPI 通信和 OpenMP 并行完成 Hamiltonian 列更新，同时复用 CDFCI 的坐标选择与更新策略。

## 1. Distributed Wavefunction

每个 determinant $j$ 具有唯一的 MPI owner：

$$
\operatorname{owner}(j)
=\operatorname{hash}(j)\bmod P,
$$

其中 $P$ 为 MPI ranks 数量。

```mermaid
flowchart TD
    D["Determinant space"] --> H["hash(det) mod P"]
    H --> R0["Rank 0"]
    H --> R1["Rank 1"]
    H --> RN["Rank P-1"]
    R0 --> T0["Local x, z, candidates"]
    R1 --> T1["Local x, z, candidates"]
    RN --> TN["Local x, z, candidates"]

    style H fill:#e5ebf7,stroke:#647fba,color:#18243d
    style T0 fill:#dff2e9,stroke:#29966f,color:#193f32
    style T1 fill:#dff2e9,stroke:#29966f,color:#193f32
    style TN fill:#dff2e9,stroke:#29966f,color:#193f32
```

每个 rank 仅维护其拥有的 determinants 对应的 $x_j$、$z_j$ 和候选坐标。全局标量 `xx`、`xz`、`energy` 和 `scale` 由 root 更新并广播，确保各 rank 使用一致的坐标评分规则。

这种分布方式不需要预先构造完整 determinant space，适合 CDFCI 中动态增长的稀疏波函数。

相关代码：

- `include/mpi/runtime.h`: `owner()`
- `include/mpi/cdfci.h`: `MPICDFCISolver::solve()`

## 2. MPI Iteration

```mermaid
flowchart TD
    A["Local coordinate selection"]
    B["Allgather local candidates"]
    C["Root selects global top-m"]
    D["Broadcast selected coordinates"]
    E["Allreduce selected x and z"]
    F["Root builds H_II and solves block update"]
    G["Broadcast dx and scale"]
    H["Distributed column enumeration"]
    I["Alltoallv column records"]
    J["Local hash update"]
    K["Allreduce exact selected z"]
    L["Scalar update and broadcast"]
    M["Local candidate generation"]

    A --> B --> C --> D --> E --> F --> G
    G --> H --> I --> J --> K --> L --> M
    M --> A

    classDef local fill:#e5ebf7,stroke:#647fba,color:#18243d
    classDef communication fill:#dff2e9,stroke:#29966f,color:#193f32
    classDef root fill:#fff0d6,stroke:#c58b35,color:#59401a

    class A,H,J,M local
    class B,D,E,G,I,K,L communication
    class C,F root
```

| Stage | Implementation |
| --- | --- |
| Coordinate selection | 各 rank 选择 local top-m，Allgather 后由 root 选择 global top-m |
| Selected values | 所有者提供选中坐标的 x、z，通过 Allreduce 同步 |
| Block solve | Root 构造 H_II、计算 dx，并广播更新量与 scale |
| Column update | 分布式枚举 Hamiltonian 列，通过 Alltoallv 按目标行发送 |
| Exact selected z | 局部部分和经过 Allreduce，由所有者覆写 |
| Scalar update | Root 更新全局标量并广播 |
| Candidate generation | 各 rank 根据本地更新结果构造下一轮候选 |

MPI 实现复用 `CoordinatePick` 和 `CoordinateUpdate` 中的串行算法策略，而不重新定义坐标选择及 block solve 方法。

## 3. Distributed Hamiltonian Update

设本轮选中的坐标集合为 $I$，则

$$
x^{(k+1)}=x^{(k)}+P_I\Delta x_I.
$$

理想的 Hamiltonian-vector product 更新为

$$
z^{(k+1)}
=z^{(k)}+H_{:,I}\Delta x_I.
$$

每条 Hamiltonian 列记录表示为

$$
(j,p,H_{jp}),\qquad p\in I.
$$

其中 $p$ 为选中坐标，$j$ 为对应的目标行。

同一批列记录用于两种不同方向的数据归集。

### 3.1 Row-wise accumulation: Alltoallv

按照目标行 $j$ 的所有权发送记录，由 `owner(j)` 计算

$$
\Delta z_j=\sum_{p\in I}H_{jp}\Delta x_p,
$$

并根据压缩阈值执行本地更新：

$$
z_j\leftarrow z_j+\Delta z_j.
$$

```mermaid
flowchart TD
    R0["Rank 0: column records"]
    R1["Rank 1: column records"]
    RN["Rank P-1: column records"]

    R0 --> A["MPI_Alltoallv"]
    R1 --> A
    RN --> A

    A --> O0["Owner 0: accumulate dz"]
    A --> O1["Owner 1: accumulate dz"]
    A --> ON["Owner P-1: accumulate dz"]

    style A fill:#dff2e9,stroke:#29966f,color:#193f32
```

同一目标行的所有贡献均发送至同一个 rank，无需跨 rank 直接写入波函数。

### 3.2 Column-wise accumulation: Allreduce

由于存储的 $z$ 可能经过压缩，需要重新计算选中坐标对应的完整 Hamiltonian-vector product：

$$
z_p^{\mathrm{exact}}
=\sum_jH_{pj}x_j^{(k+1)}.
$$

利用 Hamiltonian 的对称性，复用已有的列记录。每个 rank 计算局部部分和：

$$
s_p^{(r)}
=\sum_{\operatorname{owner}(j)=r}
H_{pj}x_j^{(k+1)}.
$$

通过 Allreduce 得到

$$
z_p^{\mathrm{exact}}
=\sum_{r=0}^{P-1}s_p^{(r)}.
$$

最终由 `owner(p)` 覆写存储的 $z_p$。

```mermaid
flowchart TD
    R0["Rank 0: local exact-z sum"]
    R1["Rank 1: local exact-z sum"]
    RN["Rank P-1: local exact-z sum"]

    R0 --> A["MPI_Allreduce"]
    R1 --> A
    RN --> A

    A --> Z["Exact selected z"]
    Z --> O["Overwrite on owner(p)"]

    style A fill:#dff2e9,stroke:#29966f,color:#193f32
    style O fill:#e5ebf7,stroke:#647fba,color:#18243d
```

| | Alltoallv | Allreduce |
| --- | --- | --- |
| Aggregation direction | Target row j | Selected column p |
| Data | Hamiltonian column records | Local partial sums |
| Purpose | Incremental z update | Exact selected z |
| Communication volume | Depends on column records | Depends on block size |
| Final writer | owner(j) | owner(p) |

两种计算共享同一批 Hamiltonian 列记录，避免重复枚举。

## 4. Column Enumeration and Hash Updates

`include/mpi/hash_batch.h` 将底层实现划分为三个模块。

```mermaid
flowchart TD
    A["ColumnSendPacker"]
    B["HashByteExchange"]
    C["HashUpdateBatch::prepare()"]
    D["HashUpdateBatch::flush()"]

    A -->|"Packed column records"| B
    B -->|"Received column records"| C
    C -->|"Accumulated updates"| D

    style A fill:#e5ebf7,stroke:#647fba,color:#18243d
    style B fill:#dff2e9,stroke:#29966f,color:#193f32
    style C fill:#fff0d6,stroke:#c58b35,color:#59401a
    style D fill:#fff0d6,stroke:#c58b35,color:#59401a
```

| Module | Responsibility |
| --- | --- |
| `ColumnSendPacker` | 并行枚举 Hamiltonian 列，并按照 owner(j) 打包记录 |
| `HashByteExchange` | 交换消息长度，通过 MPI_Alltoallv 传输缓冲区 |
| `HashUpdateBatch::prepare()` | 整理接收记录、读取旧状态、累加 dz 和精确 z 部分和 |
| `HashUpdateBatch::flush()` | 执行阈值更新、写入波函数并生成候选 |

### Column Enumeration

- 对角元和单激发由确定的 rank 生成。
- 双激发分配给全局 MPI/OpenMP 工作单元。
- 全局工作单元布局使用各 rank 实际可用的线程数。
- 每条 Hamiltonian 列记录恰好生成并发送一次。

通信层只负责传输，不包含具体数值更新规则。

### Shard-based Local Updates

MPI ownership 保证跨 rank 的唯一写入者。Rank 内通过 shard 进一步划分接收记录，避免 OpenMP 并发写入冲突。

```mermaid
flowchart TD
    A["Received records"]

    A --> B["Shard 0"]
    A --> C["Shard 1"]

    B --> J1["j1: accumulate dz1"]
    B --> J3["j3: accumulate dz3"]
    C --> J2["j2: accumulate dz2"]
    C --> J4["j4: accumulate dz4"]

    J1 --> T0["Worker thread"]
    J3 --> T0
    J2 --> T1["Worker thread"]
    J4 --> T1

    style B fill:#e5ebf7,stroke:#647fba,color:#18243d
    style C fill:#dff2e9,stroke:#29966f,color:#193f32
```

同一个目标行 $j$ 的所有记录进入同一个 shard。不同目标行仍以完整 determinant 为键，分别维护累加项。

Shard 由 OpenMP threads 动态调度，不要求 shard 与 thread 固定绑定。

### Prepare and Flush

```mermaid
flowchart TD
    A["Read old x and z"]
    B["Accumulate local dz"]
    C["Compute exact-z partial sums using updated x"]
    D["Flush local wavefunction updates"]
    E["All shards finish"]
    F["Commit size_z changes and candidates"]

    A --> B --> C --> D --> E --> F

    style A fill:#e5ebf7,stroke:#647fba,color:#18243d
    style D fill:#fff0d6,stroke:#c58b35,color:#59401a
    style F fill:#dff2e9,stroke:#29966f,color:#193f32
```

`prepare()` 必须在 `flush()` 修改本地 z 之前完成旧状态读取和精确 z 部分和计算。

所有 shard 完成写入后，才提交共享的 `size_z` 变化及候选集插入。

## 5. Hybrid MPI/OpenMP Parallelism

```mermaid
flowchart TD
    A["MPI CDFCI"]
    A --> R0["Rank 0"]
    A --> R1["Rank 1"]

    R0 --> T00["Thread 0"]
    R0 --> T01["Thread 1"]
    R0 --> T02["Thread 2"]

    R1 --> T10["Thread 0"]
    R1 --> T11["Thread 1"]

    T00 --> W0["Rank-local work"]
    T01 --> W0
    T02 --> W0

    T10 --> W1["Rank-local work"]
    T11 --> W1

    style R0 fill:#e5ebf7,stroke:#647fba,color:#18243d
    style R1 fill:#dff2e9,stroke:#29966f,color:#193f32
```

| MPI | OpenMP |
| --- | --- |
| 分布式波函数存储 | Rank-local computation |
| 全局候选汇总 | 局部候选选择 |
| 跨 rank 记录传输 | Hamiltonian 列枚举 |
| 全局标量同步 | 发送缓冲区整理 |
| 精确 z 的全局归约 | 接收记录处理 |

各 rank 可以具有不同的 OpenMP 线程数。

运行时线程预算由 CPU affinity、同节点 rank 数量、Slurm allocation 和 OpenMP 限制共同决定。显式设置 `OMP_NUM_THREADS` 会进一步限制线程数。

`coordinate_pick_threads` 仅控制坐标选择阶段：

| Value | Meaning |
| --- | --- |
| `0` | 使用当前 rank 的可用线程数 |
| Positive integer | 坐标选择线程数上限 |

运行时应检查程序启动时打印的每个 rank 的实际线程数。

相关函数：

- `configure_openmp_for_rank()`
- `refresh_parallel_layout()`

## 6. Correctness Invariants

维护 MPI 实现时，必须保持以下不变量。

| Invariant | Requirement |
| --- | --- |
| Unique ownership | x、z 和候选只由对应 owner rank 写入 |
| Unique shard writer | 同一个目标行仅由一个 shard 更新 |
| Unique contribution | 每条 Hamiltonian 列记录恰好生成并发送一次 |
| Consistent block update | dz 使用广播后的 dx |
| Exact selected z | 使用更新后的 x 计算精确部分和 |
| Update ordering | prepare 在 flush 之前读取旧状态 |
| Shared metadata | 所有 shard 完成后提交共享元数据 |
| Global synchronization | 全局标量更新后必须广播 |
| Strategy consistency | 坐标选择及更新优先复用串行策略 |

修改坐标选择或 H_II 构建时，应优先使用：

`include/solver/coordinate_strategy.h`

## 7. Current Limitations

此版本仅支持基态计算，即 `W::STATE_CAPACITY == 1`。

| Feature | MPI support |
| --- | --- |
| Ground-state CDFCI | Supported |
| Multi-state CDFCI | Unsupported |
| Hybrid MPI/OpenMP | Supported |
| Multi-coordinate update | Supported |
| `z_threshold_search` | Unsupported |
| Wavefunction load/save | Unsupported |

默认坐标策略：

| Mode | Coordinate selection | Coordinate update |
| --- | --- | --- |
| Single-coordinate | `gcd_grad` | `ls` |
| Multi-coordinate | `block_gcd_grad` | `eig` |

## 8. Validation and Performance

### Correctness Validation

优先与串行版本比较：

- Energy trajectory
- |x| and |z| diagnostics
- Candidate-set size
- Final convergence

进一步检查各 rank 的实际线程数和各 MPI 阶段计时。

由于浮点归约顺序与压缩插入顺序可能不同，不应将数学一致性等同于逐位一致性。

### Performance Considerations

以下是根据实现结构推断的潜在性能瓶颈，需要通过 benchmark 验证。

| Component | Potential bottleneck |
| --- | --- |
| Alltoallv | 消息体积、通信伙伴数量和缓冲区开销 |
| Allgather | 候选汇总及全局通信开销 |
| Root computation | 集中式坐标选择、H_II 构建和 block solve |
| Hash partitioning | Determinant 数量均衡不保证计算量均衡 |
| Shard processing | Rank 内局部工作量不均衡 |
| MPI collectives | 小 block size 下的同步延迟 |

尤其需要研究 `num_coordinates` 与 MPI ranks 数量之间的关系。

较大的 block size 可能提高通信摊销效率，但同时增加 Hamiltonian 列枚举、记录传输和 block solve 的开销。

建议分别记录：

- Local coordinate selection time
- Candidate communication time
- Block solve time
- Column enumeration time
- Alltoallv time
- Hash preparation and flush time
- Exact-z Allreduce time
- Scalar synchronization time

具体性能结果应单独记录，不应将单次测量结果视为算法的性能保证。

## Summary

MPI CDFCI 可以理解为一个 distributed, matrix-free, sparse coordinate-update engine。

其核心设计包括：

1. Hash-based ownership，实现动态稀疏波函数的分布式存储。
2. Alltoallv 与 Allreduce，分别完成按目标行和选中列的数据归集。
3. Hamiltonian 列记录复用，避免重复枚举。
4. Shard-based updates，解决 rank 内的并发更新冲突。
5. Serial strategy reuse，保持串行与 MPI 算法的一致性。

这些设计将原有 multi-coordinate descent 算法扩展至分布式内存环境，同时保留 CDFCI 不显式存储 Hamiltonian 的特点。
