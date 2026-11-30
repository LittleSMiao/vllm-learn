# vLLM MoE 多 DP 下的 `run_busy_loop` 调度笔记

> 代码版本：main（2026-12）。核心文件：`vllm/v1/engine/core.py`。

## 1. 一句话总结

MoE + DP>1 时，DP rank 之间不独立：专家层被切分在 `DP×TP`（默认）或 EP 组 `EP=TP×DP` 上，每次 forward 内部都有跨 DP 的集合通信。集合通信要求所有 rank 同序、同次数调用，因此 vLLM 把整个 DP 组变成一个锁步的 SPMD 程序：**要么全体跑 forward（没活的跑 dummy），要么全体停**。

`DPEngineCoreProc.run_busy_loop` 就是实现"全局启停 + 步调锁定"的状态机。

---

## 2. 原理

### 2.1 dense 模型的 DP：完全独立

每个 DP rank 有自己的 scheduler 和 KV cache，彼此不通信。非 MoE 的 DP rank 会被 `reconfigure_for_independent_dp_rank()` 当成 `DP=1` 处理。

### 2.2 MoE 的 DP：被专家层绑在一起

| 配置 | 专家层组织 | 通信 |
|---|---|---|
| 默认 | 专家形成大小为 `DP × TP` 的 TP 组 | 跨 DP 的 all-reduce 等 |
| `--enable-expert-parallel` | `EP_SIZE = TP × DP`，专家分布在整个 EP 组 | 跨 DP 的 all-to-all |

无论哪种，MoE 层每步的 forward 都包含跨 DP rank 的集合通信。NCCL/gloo 的集合操作是 SPMD 语义：**任一 rank 不参与，其他 rank 会在集合通信处永久阻塞**。

### 2.3 由此需要解决的三件事

| 问题 | 解法 | 代码 |
|---|---|---|
| 空闲 rank 如何参与 forward？ | 执行 dummy forward | `core.py:2489-2503`、`gpu_worker.py:1460` |
| 如何知道全组都没活了？ | `dp_group` 上周期性 CPU all-reduce | `core.py:2545-2563`、`parallel.py:869` |
| 全组暂停后，新请求如何唤醒所有 rank？ | rank 通知 DPCoordinator，coordinator 广播 `START_DP_WAVE` | `core.py:2363-2376`、`coordinator.py:411-456` |

补充：GPU worker 每步也会跨 DP 做一次 all-reduce（同步 token 数、是否 microbatch、cudagraph 模式），所以 dummy forward 必须走真实 forward 路径（`vllm/v1/worker/dp_utils.py:122-157`）。

### 2.4 状态机：wave（请求波次）

wave = 从某个 rank 收到请求开始步进，到全组 all-reduce 确认无未完成请求而一起暂停之间的连续步进期。

```
                  ┌───────────────────────────────────┐
                  │  GLOBAL PAUSED                    │
                  │  engines_running = False          │
                  │  阻塞在 _process_input_queue       │
                  └──────┬──────────────────▲─────────┘
     本地 ADD / 收到    │                  │ all-reduce 确认全局无活
     START_DP_WAVE      │                  │ rank0 发 wave_complete
                        ▼                  │
                  ┌─────────────────────────┴─────────┐
                  │  WAVE RUNNING                     │
                  │  engines_running = True           │
                  │  每步：有活的真跑，没活的跑 dummy   │
                  │  每 dp_sync_interval 步同步一次     │
                  └───────────────────────────────────┘
```

---

## 3. 名词表

### 并行与拓扑

| 名词 | 含义 |
|---|---|
| **DP / `data_parallel_size`** | 数据并行度，即 core engine 副本数 |
| **DP rank** | 引擎在 DP 组中的全局编号 |
| **`data_parallel_rank_local`** | 节点内局部 DP 编号（SPMD/离线模式） |
| **`data_parallel_index`** | 启动时原始 DP 编号；非 MoE rank 重配置后仍保留 |
| **TP** | Tensor Parallelism；每个 DP rank 拥有 `TP` 个 worker |
| **EP** | Expert Parallelism；开启后 `EP_SIZE = TP × DP` |
| **`world_size_across_dp`** | `TP × PP × DP` |
| **core engine** | 持有 scheduler 的引擎进程；MoE DP 用 `DPEngineCoreProc` |
| **worker** | 每张 GPU 上真正执行 forward 的进程 |
| **front-end** | API server 进程，负责收请求、选 rank、收输出 |
| **DPCoordinator** | 协调进程：收集负载统计、管理 wave、广播 `START_DP_WAVE` |

### 运行状态

| 名词 | 含义 |
|---|---|
| **engine step** | busy loop 的一次迭代：处理输入 → 调度 → 一次 forward → 产出 token |
| **wave** | 全组一起运行的一段连续步进期，`current_wave` 为编号 |
| **`engines_running`** | 当前是否处于 wave 中；由全局 all-reduce 驱动，实际是全局状态 |
| **local / global unfinished** | 本 rank 是否有未完成请求 / 任一 rank 是否有未完成请求 |
| **dummy forward** | 不经过 scheduler、无输出的完整模型前向 |
| **lockstep** | 所有 DP rank 每轮 forward 与集合通信次数一致 |

### 同步机制

| 名词 | 含义 |
|---|---|
| **`dp_group`** | 所有 DP rank 的进程组，gloo + CPU 张量，不占 GPU/NCCL |
| **all-reduce** | 全组参与、归约出一致结果 |
| **MAX / SUM** | `has_unfinished_dp` 用 MAX 实现 OR；`sync_dp_state` 用 SUM 同时编码"有活"与"暂停共识" |
| **`step_counter`** | 当前 wave 内的步数，所有 rank 严格一致；wave 结束清零 |
| **`dp_sync_interval`** | 全局同步间隔，默认 16，所有 rank 必须一致 |
| **`num_tokens_across_dp`** | worker 侧每步交换的各 rank token 数，供 MoE all-to-all 定长 |
| **`prefill_schedule_interval`** | prefill 节拍：只在 `step_counter % N == 0` 的步允许 prefill |

### 消息与负载均衡

| 名词 | 含义 |
|---|---|
| **`START_DP_WAVE`** | coordinator 广播的"开始第 N 波"，携带发起者 index（发起者跳过） |
| **`wave_complete`** | rank 0 告知 coordinator 第 N 波结束、全组已暂停 |
| **`start_wave`** | 引擎告知 coordinator 自己开始了第 N 波 |
| **internal LB** | 单入口部署，前端按每 rank 的 `(waiting, running, kv_cache_usage)` 选 rank |
| **external LB** | 每 rank 独立部署，外部网关 LB；引擎不发布负载统计 |
| **hybrid LB** | 节点内 vLLM 选 rank，节点间外部 LB |
| **pause 协议** | `pending_pause` + all-reduce 达成共识后置 `ignore_start_dp_wave`，防止旧消息重新唤醒 |
| **Elastic EP** | 动态扩缩 DP/EP；`ElasticEPScalingState` 由 busy loop 每轮推进 |

---

## 4. `run_busy_loop` 步骤拆解

整体骨架（`core.py:2455-2543`）：

```python
@fault_tolerant_wrapper
def run_busy_loop(self):
    while self._handle_shutdown():
        was_running = self.engines_running          # ① 记录入口状态
        self._process_input_queue()                 # ② 等活 / 收消息
        self._maybe_publish_request_counts()        # ③ stats（step 前）
        ...推进 eep_scaling_state...                # ④ 弹性 EP
        executed = self._process_engine_step()      # ⑤ 一次 engine step
        self._maybe_publish_request_counts()        # ⑥ stats（step 后）

        local_unfinished = self.scheduler.has_unfinished_requests()
        if not executed:
            if not local_unfinished and not self.engines_running:
                continue                            # ⑦a 全局空闲，回去阻塞
            elif not self.model_executor.is_sleeping:
                self.execute_dummy_batch()          # ⑦b 空转 forward

        self.engines_running = self._has_global_unfinished_reqs(local_unfinished)  # ⑧
        if not self.engines_running:
            ...发 wave_complete...                  # ⑨ wave 结束
            self.current_wave += 1
            self.step_counter = 0
        elif not was_running and self.has_coordinator and self.dp_rank == 0 \
             and not self.pending_pause:
            ...发 start_wave...                     # ⑩ 上升沿通知
```

### ② `_process_input_queue()`：等活

- `has_work() = engines_running or scheduler.has_requests() or batch_queue`
- 全局暂停时三者皆假，阻塞在 `input_queue.get()`，不占 CPU
- 输入 IO 线程把 ZMQ 消息塞进 `input_queue`：`ADD` / `ABORT` / `UTILITY` / `WAKEUP` / `START_DP_WAVE`
- `START_DP_WAVE`（`core.py:2409-2427`）：`new_wave >= current_wave` 且不是发起者 → 更新 wave，空闲则 `engines_running = True`。**这是空闲引擎被唤醒的入口**

### ③ / ⑥ 发布负载 stats

仅在 internal/hybrid LB（`publish_dp_lb_stats`）时：

```python
counts = self.scheduler.get_request_counts()   # (waiting, running)
if counts != self.last_counts:
    stats = SchedulerStats(*counts, kv_cache_usage=...,
                           step_counter=self.step_counter,
                           current_wave=self.current_wave)
    self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))
```

`client_index = -1` 表示走 coordinator socket。step 前后各发一次保证新鲜度。

### ⑤ `_process_engine_step()`：真正一步

```python
if not self.scheduler.has_requests():
    return {}, False
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
...
return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

返回值 `executed` 决定下一步是否需要 dummy 补位。注意 `executed=False` 不代表无事可做：请求可能因 KV 未就绪、抢占等原因无法调度。

### ⑦ dummy 分支的三种情况

| 情况 | 条件 | 行为 |
|---|---|---|
| 全局空闲 | 本地无未完成请求 且 `engines_running=False` | `continue`，跳过 all-reduce（上次同步已确认全局无活，各 rank 行为一致） |
| 组内还有活 | 本地有未完成请求，或 `engines_running=True` | 执行 dummy forward，参与本步集合通信 |
| 睡眠模式 | `model_executor.is_sleeping` | 权重已 offload，跳过 dummy |

dummy 落地路径：

```
EngineCore.execute_dummy_batch
  → model_executor.execute_dummy_batch (collective_rpc)
  → Worker.execute_dummy_batch
  → model_runner._dummy_run(num_tokens=uniform_decode_query_len,
                            uniform_decode=True, randomize_inputs=...)
```

走与真实请求相同的 forward 路径（含 `coordinate_batch_across_dp`、MoE all-to-all、cudagraph dispatch），只是不经过 scheduler、不产出结果。

### ⑧ `_has_global_unfinished_reqs()`：全局同步

```python
self.step_counter += 1
if self.step_counter != 1 and self.step_counter % self.dp_sync_interval != 0:
    return True                              # 非同步步：继续跑

has_unfinished, pause_consensus = self.parallel_config.sync_dp_state(
    self.dp_group, has_unfinished=local_unfinished,
    pending_pause=self.pending_pause)
if pause_consensus:
    self.ignore_start_dp_wave = True
    self.pending_pause = False
return has_unfinished
```

要点：

1. **不是每步都 all-reduce**：`dp_sync_interval` 默认 16，降低开销。
2. **非同步步直接返回 `True`**：全局状态只可能在同步点改变；这期间禁止任何 rank 提前停，保证所有 rank 都能到达下一个同步点。
3. **第 1 步也同步**：wave 刚启动时若请求已被 abort 或是过期唤醒，只需 1 个 dummy 步就能结束，而不是白跑一个 interval。
4. `sync_dp_state` 用 2 元素张量做 SUM all-reduce（`parallel.py:869-894`）：
   - `[0]`：本 rank 是否有未完成请求 → `SUM > 0` 即全局 OR；
   - `[1]`：是否 `pending_pause` → `SUM == dp_size` 为暂停共识；
   - 返回 `has_unfinished_global = sum[0] > 0 or pause_count % dp_size != 0`。

**步调为什么能锁住**：每个 rank 每轮循环恰好调用一次 `_has_global_unfinished_reqs`；真实 forward 与 dummy forward 都算一次 forward，所以 `step_counter` 全组一致。

### ⑨ wave 结束

```python
if not self.engines_running:
    if self.dp_rank == 0 or not self.has_coordinator:
        client_index = -1 if self.has_coordinator else 0
        self.output_queue.put_nowait(
            (client_index, EngineCoreOutputs(wave_complete=self.current_wave)))
    self.current_wave += 1
    self.step_counter = 0
```

- 有 coordinator：只有 rank 0 发 `wave_complete`；coordinator 将 wave 推进到 `wave+1`、`engines_running=False` 并发布给前端。
- 无 coordinator（离线 SPMD）：每个 rank 发给自己的同进程前端。
- all-reduce 结果全局一致，所以清零在所有 rank 上同时发生。之后回到顶部阻塞。

### ⑩ wave 上升沿通知

rank 0 从"入口时暂停"变为"本轮在跑"时，主动向 coordinator 发 `start_wave`。正常情况下唤醒链条由收到请求的 rank 发起；这个边沿通知是**状态镜像**，防止 coordinator 假设自己广播的 `START_DP_WAVE` 一定生效（暂停共识期间引擎会丢弃它）。`resume_scheduler` 恢复后也靠它同步状态。

### 附：`add_request` 的唤醒逻辑

```python
def add_request(self, request, request_wave=0):
    super().add_request(request, request_wave)
    if self.has_coordinator:
        if request_wave > self.current_wave:
            self.current_wave = request_wave
        if not self.engines_running and pause_state == PauseState.UNPAUSED:
            self.engines_running = True
            self.output_queue.put_nowait(
                (-1, EngineCoreOutputs(start_wave=self.current_wave)))
```

前端给请求打上 `current_wave`；暂停中的 rank 收到请求后置 `engines_running=True` 并通知 coordinator，由后者广播 `START_DP_WAVE` 唤醒其他 rank。`request_wave` 用于覆盖"请求已路由但 wave_complete 尚未被前端看到"的竞态。

---

## 5. 一次完整 wave 的时间线（DP=4，internal LB）

假设全空闲，`current_wave = 7`，`dp_sync_interval = 16`：

```text
t0  前端按统计选中 rank 2，发 ADD（wave=7）
t1  rank2: add_request → engines_running=True
            → 向 coordinator 发 start_wave(7)
            → 本步进入 forward（在 MoE all-to-all 处等待其他 rank）

t2  coordinator: 收到 start_wave(7) → current_wave=7, engines_running=True
            → 广播 START_DP_WAVE(7, exclude=2)
            → 向前端发布 (counts, wave=7, running=True)

t3  rank0/1/3: 收到 START_DP_WAVE → engines_running=True
            → 无请求可调度（executed=False）→ 执行 dummy forward
            → 4 个 rank 同时进入集合通信，rank2 解除阻塞

t4… 每步: rank2 decode；rank0/1/3 dummy；step_counter 同步递增
     step 1: 立即同步一次 → 有人有活 → 继续
     step 2~15: 不同步，直接返回 True
     step 16/32/…: 再次同步

tN  某个同步步：全组都已无未完成请求 → SUM=0 → engines_running=False
     同一轮所有 rank：rank0 发 wave_complete(7)；
     current_wave := 8；step_counter := 0

tN+1 coordinator: current_wave=8, engines_running=False，发布给前端
     所有 rank 回到顶部阻塞

tN+2 之后的新请求带 wave=8，重复上述过程
```

关键点：rank2 可能第 10 步就完成了请求，但它必须继续 dummy 到第 16 步的同步点——提前停会让其他 rank 的集合通信永远等它。

---

## 6. 配套机制

### prefill 节拍

```python
def _should_throttle_prefills(self):
    return (self.prefill_schedule_interval > 1
            and self.step_counter % self.prefill_schedule_interval != 0)
```

传給 `scheduler.schedule(throttle_prefills=...)`，非节拍步推迟 prefill。因为 `step_counter` 全组一致，所有 rank 在同一步做 prefill、其余步只做 decode，避免"每步都有某个 rank 的长 prefill 拖慢全体"。默认值 1 = 关闭；若节拍步无法排空等待队列，调度器会关闭节流（`prefill_capacity_bound`）。

### 负载统计与 internal LB

- 引擎按需把 `(waiting, running, kv_cache_usage, step_counter, wave)` 发到 coordinator；
- coordinator 按 `(wave, step_counter)` 排序、在 step 边界快照，约每 100ms 发布给前端；
- 前端打分选 rank：`score = max(client_count*inflight, waiting+running)`，KV 压力高时对 waiting 加惩罚，取最小者；
- external LB 下不发布统计，coordinator 只做 wave 协调。

### 暂停与弹性 EP

- **两阶段暂停**：各 rank 先置 `pending_pause` 并强制进入 stepping，all-reduce 达成共识后全体一起停，同时置 `ignore_start_dp_wave` 屏蔽在途 `START_DP_WAVE`；恢复时 `resume_scheduler` 清标志并用 `has_unfinished_dp`（MAX all-reduce）做全组 barrier。
- **Elastic EP**：`reinitialize_distributed` 创建 `ElasticEPScalingState`；busy loop 每轮 `state.progress()` 推进切换，期间 `process_input_queue_block=False` 避免阻塞。

---

## 7. 快问快答

**Q：`engines_running` 是本地状态还是全局状态？**
代码上是每进程字段，但由全局 all-reduce 驱动、wave 内保持 True，语义上是"全组是否在运行"。只有本地 `scheduler.has_requests()` 能让暂停中的 rank 自行启动。

**Q：为什么空闲 rank 不 sleep，而要跑 dummy？**
GPU worker 每步都有跨 DP 的 `coordinate_batch_across_dp` all-reduce，MoE 还有 all-to-all；少一次 forward 其他 rank 就会挂住。

**Q：为什么引擎层同步用 CPU/gloo？**
引擎进程不一定持有 CUDA 设备；CPU 张量 + gloo 避免干扰模型 forward 的 GPU 流。`dp_group` 通过 store 动态协商端口（stateless）。

**Q：`dp_sync_interval` 调大有什么代价？**
同步更省，但全局空闲后最多多跑 `interval-1` 个 dummy 步才停。所有 rank 必须一致，否则同步次数不匹配会 hang。

**Q：`step_counter` 为什么一定一致？**
每 rank 每轮最多调用一次 `_has_global_unfinished_reqs`；wave 内的循环次数由全局 `engines_running` 与 dummy 机制保证相同；`continue` 路径只在全组同时空闲时发生；wave 结束所有 rank 同时清零。

**Q：暂停协议解决什么？**
避免"部分 rank 已停、部分还在跑"导致集合通信 hang，同时防止旧 `START_DP_WAVE` 把暂停中的引擎重新唤醒。

**Q：elastic EP 在 busy loop 里做什么？**
每轮推进扩缩容状态机；切换期间不阻塞在输入队列；完成后清理状态，新 rank 按需自行 `resume_scheduler`。

---

## 8. 源码索引

| 内容 | 位置 |
|---|---|
| DP busy loop | `vllm/v1/engine/core.py:2455-2543` |
| 全局同步 | `vllm/v1/engine/core.py:2545-2563`、`vllm/config/parallel.py:858-894` |
| dummy 分支 | `vllm/v1/engine/core.py:2488-2503`、`vllm/v1/worker/gpu_worker.py:1460-1468` |
| 请求 / 唤醒 | `vllm/v1/engine/core.py:2363-2376`、`vllm/v1/engine/core.py:2409-2427` |
| 负载统计 | `vllm/v1/engine/core.py:2429-2444`、`vllm/v1/engine/coordinator.py:357-444`、`vllm/v1/engine/core_client.py:1751-1804` |
| 引擎类型选择 | `vllm/v1/engine/core.py:1536-1545` |
| prefill 节拍 | `vllm/v1/engine/core.py:2446-2453`、`vllm/v1/core/sched/scheduler.py:677-731` |
| 每步 DP 协调 | `vllm/v1/worker/dp_utils.py:122-157`、`vllm/v1/worker/gpu_model_runner.py:3745-3768` |
| 文档 | `docs/serving/data_parallel_deployment.md`、`docs/serving/expert_parallel_deployment.md` |

---

## 9. 记忆口诀

> **每步决定全组要不要 forward；要，则每 rank 各跑一次（真 batch 或 dummy）；每 N 步 all-reduce 一次决定全组何时一起停；coordinator 把"某个 rank 有新活"变成"全组一起启动"；负载统计用于前端选 rank。**
