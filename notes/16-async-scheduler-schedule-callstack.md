# AsyncScheduler：一次 `self.schedule` 的完整调用栈

> 仓库 HEAD `59132476ae`（2026-12-03）。所有 `file:line` 已逐条与源码比对。
> 本文为静态阅读，未做运行时验证；凡属推断会显式标注「推断」。
> 工作区对 `vllm/v1/engine/core.py` 只有行尾注释改动，行号不受影响。
>
> 关联笔记：[15-vllm-v1-scheduler.md](15-vllm-v1-scheduler.md) 讲通用
> `Scheduler` 的调度算法与 batch 组装；本文只讲 **AsyncScheduler 这一条路**：
> 一个请求怎么进 EngineCore、怎么落到 `self.schedule(...)`、异步调度器在这个
> 链路上改了什么、结果怎么回收。

---

## 0. 一句话答案

`AsyncScheduler` 只是 `Scheduler` 的两个 override
（`vllm/v1/core/sched/async_scheduler.py:25-57,59-80`），**调度主流程完全复用父类**。
从 EngineCore 收到请求到 `self.schedule` 返回，一共四个阶段：

```
① 收请求   ZMQ 线程 preprocess → input_queue
② 进队列   busy loop 取 input_queue → EngineCore.add_request → Scheduler.add_request
③ 调度     step_fn() → Scheduler.schedule(...)          ← 本文重点
④ 回收     Scheduler.update_from_output(...) → output_queue
```

`schedule()` 本身的语义没变：**在 token 预算和 KV block 预算内，把每个请求的
`num_computed_tokens` 往 `num_tokens_with_spec` 推**
（`vllm/v1/core/sched/scheduler.py:679-688`）。

AsyncScheduler 只做一件事：**不等上一步的采样结果回来，就把「将要产生的 token」
先记成 placeholder 并计入 `num_computed_tokens`，让下一条请求/下一步调度可以立刻继续**
（`async_scheduler.py:45-50`）。代价是 scheduler 侧的计数在一段时间内是「乐观值」，
要在 `update_from_output` 里按实际接受/拒绝回滚
（`scheduler.py:2289-2328`）。

---

## 1. 全景调用栈

### 1.1 请求到达（ZMQ 输入线程）

```text
EngineCoreProc.process_input_sockets                 vllm/v1/engine/core.py:1924
└─ (ZMQ DEALER 收到 ADD 帧)                          core.py:1993
   ├─ preprocess_add_request(req)                    core.py:1996 → 1116
   │  ├─ mm_receiver_cache.get_and_update_features   core.py:1126
   │  ├─ Request.from_engine_core_request(...)       core.py:1130
   │  └─ structured_output_manager.grammar_init(req) core.py:1137
   └─ self.input_queue.put_nowait((type, request))   core.py:2031
```

注意：`preprocess_add_request` 在 **socket IO 线程**里跑，和 GPU forward 并行；
`Request` 对象在这里构造完成（`vllm/v1/request.py:244`），
所以 `block_hashes` / `is_prefill_chunk=False` / `num_output_placeholders=0`
这些字段在进入 scheduler 之前就已经就位（`request.py:161-201`）。

### 1.2 busy loop 取走请求

```text
EngineCoreProc.run_busy_loop                         core.py:1612
├─ _process_input_queue                              core.py:1616 → 1638
│  ├─ has_work()                                     core.py:1641 → 1599
│  │     = engines_running | scheduler.has_requests() | batch_queue
│  └─ _handle_client_request(type, req)              core.py:1655 → 1742
│     └─ [ADD] EngineCore.add_request(req, wave)     core.py:1748 → 1752
│        └─ _reject_add_in_shutdown / _reject_add_while_paused   core.py:1776 / 1787
│           └─ Scheduler.add_request(request)        core.py:548 → scheduler.py:2802
│              └─ _enqueue_waiting_request(request)  scheduler.py:2819 → 2642
│                 ├─ kv_holding_waiting.add_request  scheduler.py:2646
│                 └─ waiting.add_request            scheduler.py:2648
├─ _maybe_publish_request_counts                     core.py:1618
└─ _process_engine_step                              core.py:1620 → 1669
   ├─ step_fn()                                      core.py:1674
   ├─ output_queue.put_nowait(...)                   core.py:1676-1677
   └─ post_step(model_executed)                      core.py:1679 → 689
```

DP 场景走的是 `DPEngineCoreProc.run_busy_loop`（`core.py:2456`），
多了一步 wave 协调（`_has_global_unfinished_reqs`，`core.py:2545`），
但 `_process_engine_step()` → `step_fn()` 这一段完全相同（`core.py:2485`）。

### 1.3 `step_fn` 的分叉：`step` 还是 `step_with_batch_queue`

```text
EngineCore.__init__                                  core.py:205
├─ batch_queue_size = vllm_config.max_concurrent_batches
└─ if batch_queue_size > 1: batch_queue = deque(maxlen=...)   core.py:209-211
   step_fn = self.step if batch_queue is None else self.step_with_batch_queue
                                                     core.py:227-229
```

`max_concurrent_batches`（`vllm/config/vllm.py:588-598`）：

| 配置 | 返回值 |
|---|---|
| `async_scheduling` + V2 model runner | `pp_size + 1` |
| `async_scheduling` + V1 model runner + `pp_size <= 1` | `2` |
| 其它（含纯 PP） | `pp_size` |

**所以只要开了 async scheduling，`max_concurrent_batches >= 2`，`batch_queue` 非空，
单卡 LLM 默认走的是 `step_with_batch_queue`，不是 `step`。**（这是由上面几行直接推出的，
不是运行时观测。）两条路都会调用 `self.scheduler.schedule(...)`：

```text
EngineCore.step                                      core.py:657
├─ if not scheduler.has_requests(): return {}, False  core.py:665
├─ scheduler_output = scheduler.schedule(t)          core.py:667   ← 入口 A
├─ future = model_executor.execute_model(so, non_block=True)  core.py:668
├─ grammar_output = scheduler.get_grammar_bitmask(so)         core.py:669 → 2172
├─ model_output = future.result()                    core.py:674
├─ if model_output is None: sample_tokens(grammar)   core.py:675-676
├─ _process_aborts_queue()                           core.py:680 → 814
├─ scheduler.update_from_output(so, model_output)    core.py:681 → scheduler.py:2203
└─ return outputs, total_num_scheduled_tokens > 0    core.py:687

EngineCore.step_with_batch_queue                     core.py:698
├─ scheduler_output = scheduler.schedule(t)          core.py:725   ← 入口 B
├─ exec_future = execute_model(so, non_block=True)   core.py:727
├─ (pooling 或无 token) future = exec_future         core.py:733-735
├─ else grammar → sample_tokens(non_block=True)      core.py:737-745
├─ batch_queue.appendleft((future, so, exec_future)) core.py:753
├─ [队列未满] return None, model_executed            core.py:754-759
└─ [队列已满] future, so, exec_future = batch_queue.pop()   core.py:768
   ├─ model_output = future.result()                 core.py:773
   └─ scheduler.update_from_output(so, model_output) core.py:783
```

关键点：`execute_model(..., non_block=True)` 返回的是 `Future`，而真正的采样结果
可能是 `AsyncModelRunnerOutput`（`vllm/v1/worker/gpu_model_runner.py:269`），
`Future.result()` 在 uniproc 执行器里最终调用 `async_output.get_output()`
才能拿到 host 侧 token（`vllm/v1/executor/uniproc_executor.py:32-48`；
`multiproc_executor.py:1095-1103`）。

### 1.4 `schedule()` 内部（一次调用的完整骨架）

```text
Scheduler.schedule(throttle_prefills)                scheduler.py:677
├─ current_step += 1                                 scheduler.py:678
├─ 预算初始化                                        scheduler.py:690-722
│  ├─ token_budget  = max_num_scheduled_tokens       scheduler.py:697
│  ├─ input_budget  = max_num_batched_tokens         scheduler.py:700
│  ├─ draft_slots   = spec.max_num_new_slots_for_drafting   scheduler.py:699
│  └─ drafts_needed = not can_skip_drafts            scheduler.py:712
├─ kv_cache_manager.new_step_starts()                scheduler.py:724 → kv_cache_manager.py:927
├─ defer_prefills ← DP cadence + 本地 cadence        scheduler.py:728-769
│
├─ 【阶段 1】RUNNING 循环                            scheduler.py:771-1004
│  ├─ 跳过条件：max_tokens 已到 / PP cadence / defer  scheduler.py:778-804
│  ├─ num_new_tokens = 预算截断                      scheduler.py:817-835
│  ├─ encoder / MTP lookahead 修正                   scheduler.py:848-867
│  ├─ kv_cache_manager.allocate_slots(...)           scheduler.py:892
│  │  └─ 失败 → _preempt_request(...) 重试/放弃      scheduler.py:950 / 1744
│  └─ 记账：num_scheduled_tokens / spec / encoder    scheduler.py:965-1004
│
├─ 【阶段 2】WAITING 循环                            scheduler.py:1017-1558
│  ├─ kv_holding_waiting 优先，其次 waiting          scheduler.py:1033-1042
│  ├─ _handle_blocked_waiting_request                scheduler.py:1047 → 3361
│  ├─ 前缀缓存查找 + connector 远端命中               scheduler.py:1078-1224
│  │  ├─ _get_local_prefix_cache_hit(...)            scheduler.py:642 → 1090
│  │  └─ connector.get_num_new_matched_tokens(...)   scheduler.py:1101
│  ├─ 算本步 num_new_tokens（含 spec 对齐 padding）   scheduler.py:1253-1361
│  ├─ kv_cache_manager.allocate_slots(...)           scheduler.py:1398
│  ├─ 异步 KV load → WAITING_FOR_REMOTE_KVS 并跳过    scheduler.py:1462-1493
│  └─ 准入：running.append, status=RUNNING            scheduler.py:1495-1552
│
├─ 断言 & 计数                                        scheduler.py:1567-1587
│  ├─ num_executed_steps += 1 (有 token 时)           scheduler.py:1571-1572
│  └─ last_prefill_step 盖戳（本地 cadence）          scheduler.py:1576-1577
│
├─ 组装 SchedulerOutput                               scheduler.py:1590-1695
│  ├─ NewRequestData / CachedRequestData              scheduler.py:1593-1619
│  ├─ kv_connector_block_state / block copies         scheduler.py:1629-1655
│  ├─ dynamic SD: num_spec_tokens_to_schedule         scheduler.py:1658-1662
│  └─ SchedulerOutput(...)                            scheduler.py:1673
├─ connector metadata（KV / aux / EC）                scheduler.py:1701-1717
├─ defer_block_free: sched_step_seq += 1              scheduler.py:1724-1725
└─ _update_after_schedule(scheduler_output)           scheduler.py:1727-1728
   ├─ Scheduler._update_after_schedule                scheduler.py:1789-1821
   └─ AsyncScheduler._update_after_schedule           async_scheduler.py:25-57   ← 改点 1
```

---

## 2. 请求到达侧：三个容易看错的地方

### 2.1 `add_request` 不调度，只入队

```python
def add_request(self, request: Request) -> None:
    existing = self.requests.get(request.request_id)
    if existing is not None:
        ...  # 流式输入：追加下一段输入，或结束会话
    else:
        if request.resumable:
            request.streaming_queue = deque()
        self._enqueue_waiting_request(request)
        self.requests[request.request_id] = request
        if self.connector is not None:
            self.connector.on_new_request(request)
```

（`scheduler.py:2802-2833`）

`_enqueue_waiting_request` 按「是否还持有 KV block」分两个队列
（`scheduler.py:2642-2648`）：

- 持有 block（比如异步 KV load 完成、preempted 重入）→ `kv_holding_waiting`
- 其它 → `waiting`

这两个队列**都在 `schedule()` 的 WAITING 阶段消费**，只是 `kv_holding_waiting` 先被清空
（`scheduler.py:1033-1035`）。`deferred_waiting` 不是一个独立队列，而是「本步被扫描跳过
或处于阻塞状态」的请求集合（`scheduler.py:229-231`）：`skip_request` 往里加
（`scheduler.py:1022-1028`），`_enqueue_waiting_request` 也会把阻塞状态加进去
（`scheduler.py:2643-2644`）；它被用来算 `prefill_capacity_bound`
（`scheduler.py:1562-1564`）。

### 2.2 预填充请求「第一次被调度」= 在 WAITING 循环里被准入

`schedule()` 的 RUNNING 阶段只处理已经在 `self.running` 里的请求。新请求在这一步的
产物是：`num_new_tokens` 算出 → `allocate_slots` 成功 → `running.append(request)`
→ `status = RUNNING`（`scheduler.py:1495-1521`）。

chunked prefill 的后续 chunk 已经不在 waiting 里：下一步它出现在 `self.running`，
由 RUNNING 循环继续推进（`scheduler.py:817-835`）。这就是「scheduler 没有 prefill
phase / decode phase」的直接后果。

### 2.3 RUNNING 循环里第一个 `continue` 是 AsyncScheduler 相关的

```python
if (
    request.num_output_placeholders > 0
    and request.num_computed_tokens + 2 - request.num_output_placeholders
    >= request.num_prompt_tokens + request.max_tokens
):
    req_index += 1
    continue
```

（`scheduler.py:778-792`）

因为 async 调度器已经把「上一步已调度、结果未回」的 token 记进
`num_computed_tokens`，这里要判断「即使 draft 全被拒绝，这一步也已经到达
`max_tokens`」，从而**避免多调度一步**（注释原文：`Avoid scheduling an extra step
when we are sure that the previous step has reached request.max_tokens`）。
普通 `Scheduler` 里 `num_output_placeholders` 恒为 0，这段永远不触发。

---

## 3. `schedule()` 逐段拆解

### 3.1 预算

| 预算 | 来源 | 用途 |
|---|---|---|
| `token_budget` | `max_num_scheduled_tokens`，即 `max_num_batched_tokens`（`scheduler.py:138-142,697`） | 本步可调度 token 总数 |
| `input_budget` | `max_num_batched_tokens`（`scheduler.py:700`） | 输入行数上限；每调度一个 token 还要额外扣 `draft_slots`（`scheduler.py:971,1519`） |
| `encoder_compute_budget` | `max_num_encoder_input_tokens`（`scheduler.py:707`） | 多模态 encoder 计算预算 |
| `draft_slots` | `spec.max_num_new_slots_for_drafting`（`scheduler.py:699`） | 给 drafter 预留的行数 |

`PAUSED_ALL` 直接把 `token_budget` 置 0（`scheduler.py:701-703`），
所以暂停期间 `schedule()` 仍然会被调用，但一个 token 都不排。

### 3.2 两个 prefill 节流闸门

1. **DP 侧**：`throttle_prefills` 由 `EngineCore._should_throttle_prefills()` 传入。
   基类恒返回 `False`（`core.py:652-655`）；`DPEngineCoreProc` 按
   `step_counter % prefill_schedule_interval` 决定（`core.py:2446-2453`）。
   scheduler 侧只在其为 `True` 且尚未 capacity-bound 时 `defer_prefills = True`
   （`scheduler.py:728-730`）。
2. **本地 cadence**：非 DP 时由 `local_prefill_interval` 自己计数
   （`scheduler.py:389-406,758-769`），间隔未到就 defer。

`defer_prefills` 打开后：RUNNING 里的 prefill chunk 被跳过（`scheduler.py:800-804`），
WAITING 里的 prefill 直接 `break`（`scheduler.py:1253-1256`），**decode 照常跑**。

### 3.3 RUNNING 阶段（`scheduler.py:771-1004`）

对每个 request 依次做：

1. 跳过：`max_tokens` 已到（async）/ `next_decode_eligible_step`（V2+PP+async）/
   defer prefill / EC 输入仍在途（`scheduler.py:778-815`）；
2. 算 `num_new_tokens`，然后逐层截断：`long_prefill_token_threshold` →
   `token_budget` / `input_budget - draft_slots` → `max_model_len` →
   Mamba block 对齐（`scheduler.py:817-841`）；
3. 多模态输入调度、MTP lookahead 保留（`scheduler.py:848-867`）；
4. `allocate_slots`；失败则抢占 `running[-1]`（priority 策略下按
   `(priority, arrival_time)` 取最大者），抢占后重试，直到成功或无人可抢
   （`scheduler.py:890-958`）。

```python
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(
        request, num_new_tokens, num_lookahead_tokens=self.num_lookahead_tokens
    )
    if new_blocks is not None:
        break
    ...
    preempted_req = self.running[-1]        # FCFS
    self._preempt_request(preempted_req, ...)
```

`_preempt_request` 的关键动作（`scheduler.py:1744-1787`）：

```python
self._free_request_blocks(request)
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
request.num_stale_output_tokens = request.num_in_flight_tokens
request.num_output_placeholders = 0
self.waiting.prepend_request(request)
```

注意 `num_output_placeholders` 被清零、`num_stale_output_tokens` 接过 in-flight 的账
——这正是 AsyncScheduler 场景下「抢占时正在飞行的输出不能改动计数」的处理。
`update_from_output` 里会按 `num_stale_output_tokens` 逐步扣减
（`scheduler.py:2261-2266`），`AsyncScheduler._update_request_with_output` 里
`if not is_stale` 才扣 placeholder（`async_scheduler.py:71-73`，注释解释了
「预抢占时 placeholder 已归零，stale 投递再减会下溢」）。

### 3.4 WAITING 阶段（`scheduler.py:1017-1558`）

```text
前置条件：本步没有发生过抢占（scheduler.py:1018）
循环条件：token_budget > 0，且队列非空，且未超过 max_num_active_reqs
```

每一步：

| 步骤 | 代码 | 说明 |
|---|---|---|
| 取队首（不弹出） | `peek_request` `scheduler.py:1044` | 后续判定失败要能回队列 |
| 阻塞状态检查 | `_handle_blocked_waiting_request` `scheduler.py:1047` | 远程 KV / grammar / 流式输入 |
| stale 输出检查 | `scheduler.py:1052-1057` | 有新输出未交付时不 resume |
| LoRA 槽位 | `scheduler.py:1059-1070` | 超过 `max_loras` 就跳过 |
| 前缀缓存 | `scheduler.py:1078-1224` | 本地命中 + connector 远端命中 + replay |
| 算 `num_new_tokens` | `scheduler.py:1253-1361` | chunked prefill 决定是否 `break` |
| `allocate_slots` | `scheduler.py:1398` | 失败就 `break`（不再接纳后面的） |
| 准入 | `scheduler.py:1495-1552` | `pop_request` → `running.append` → `num_scheduled_tokens` |

被跳过的请求不会丢：收集到 `step_skipped_waiting` / `step_skipped_kv_holding`，
循环末尾按原相对顺序 `prepend_requests` 回去（`scheduler.py:1554-1558`）。

前缀缓存命中上限是 `num_tokens - 1`，因为最后一个 token 必须重算才能出 logits
（`vllm/v1/core/kv_cache_manager.py:293-300`）。

### 3.5 组装 `SchedulerOutput`（`scheduler.py:1590-1695`）

```python
scheduler_output = SchedulerOutput(
    scheduled_new_reqs=new_reqs_data,          # 完整 prompt（首次出现）
    scheduled_cached_reqs=cached_reqs_data,    # 只发 diff
    num_scheduled_tokens=num_scheduled_tokens,
    total_num_scheduled_tokens=total_num_scheduled_tokens,
    scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
    scheduled_encoder_inputs=scheduled_encoder_inputs,
    preempted_req_ids=self.reset_preempted_req_ids,
    finished_req_ids=self.finished_req_ids,
    ...
    num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
    skip_drafts=not drafts_needed,
)
```

（`scheduler.py:1673-1695`，字段定义见 `vllm/v1/core/sched/output.py:232-318`）

三个 async/PP 相关字段值得单独记：

- `num_spec_tokens_to_schedule`（`output.py:307-309`）：下一步要排多少个 spec 槽位。
  dynamic SD 时由 `dynamic_sd_lookup[len(num_scheduled_tokens)]` 决定
  （`scheduler.py:1658-1662`）。
- `skip_drafts`（`output.py:315-318`）：「本步之后产生的 draft 一定用不上」时置位，
  drafter 可以跳过 propose。判定在 `_drafts_unused`（`scheduler.py:483-525`）。
- `pending_structured_output_tokens`（`output.py:275-277`）：只有 AsyncScheduler 会置位
  （`async_scheduler.py:37-39`）。它让 `step_with_batch_queue` 推迟 sampling，
  等上一步输出到达后再算 grammar bitmask（`core.py:737-749,792-810`）。

`CachedRequestData.num_output_tokens` 写的是
`req.num_output_tokens + req.num_output_placeholders`（`scheduler.py:1911-1913`）——
即把乐观占位也算成「worker 侧应已有这么多输出 token」，worker 据此对齐自己的缓存。

### 3.6 收尾记账：`_update_after_schedule`

父类只做三件事（`scheduler.py:1789-1821`）：

```python
request.num_computed_tokens += num_scheduled_token
request.num_in_flight_tokens += num_scheduled_token
request.is_prefill_chunk = request.num_computed_tokens < (
    request.num_tokens + request.num_output_placeholders
)
```

然后清空 `finished_req_ids` / `reset_preempted_req_ids`（`scheduler.py:1820-1821`），
这两个集合的内容已经在 `SchedulerOutput` 里发给了 worker。

**为什么必须在产出 `SchedulerOutput` 之后才推进 `num_computed_tokens`**：worker
要靠旧的 `num_computed_tokens` 决定从 prompt 的哪个位置取输入 token
（`scheduler.py:1790-1799` 的注释）。

---

## 4. AsyncScheduler 到底改了哪里

### 4.1 `__init__`：placeholder 模板与 PP cadence

```python
self._spec_token_placeholders = [-1] * self.num_spec_tokens
self.pp_size = self.parallel_config.pipeline_parallel_size
self.decode_stagger = self.pp_size
if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
    self.decode_stagger = 1
```

（`async_scheduler.py:15-23`）

`[-1] * K` 是一个**可复用的只读 list**：所有请求在这一步共享同一个 placeholder 模板，
代价也在这里——它会被直接赋给 `request.spec_token_ids`
（`async_scheduler.py:50`），所以之后任何地方都不能原地修改这个 list。

### 4.2 `_update_after_schedule`：乐观记账 + spec 槽位流水线

```python
def _update_after_schedule(self, scheduler_output):
    super()._update_after_schedule(scheduler_output)          # 先做父类记账
    spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
    self._spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
    for req_id in scheduler_output.num_scheduled_tokens:
        request = self.requests[req_id]
        if request.is_prefill_chunk:
            continue
        scheduler_output.pending_structured_output_tokens |= (
            request.use_structured_output and request.num_output_placeholders > 0
        )
        cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
        request.num_output_placeholders += (
            self.num_sampled_tokens_per_step + cur_num_spec_tokens
        )
        request.spec_token_ids = self._spec_token_placeholders
        if self.use_v2_model_runner:
            request.next_decode_eligible_step = self.current_step + self.decode_stagger
```

（`async_scheduler.py:25-57`）

逐条解释：

1. **`num_output_placeholders += 1 + K`**：本步会产出 1 个 bonus token（decode/
   推理模型）加 K 个 spec token。prefill chunk 不采样，所以被 `continue` 跳过；
   diffusion 的 `num_sampled_tokens_per_step == 0`（`scheduler.py:151-160`），
   只占 canvas（spec）那部分。
2. **`request.spec_token_ids = placeholders`**：把「下一步要排 K 个 spec 槽位」这件事
   提前写进请求。下一步的 `schedule()` 会在 RUNNING 阶段读到它，算出
   `num_scheduled_spec_tokens` 并塞进 `scheduled_spec_decode_tokens`
   （`scheduler.py:977-993`），然后把它清空。真实 draft id 由 worker 在采样时回填
   （`gpu_model_runner.py:3419-3423`，`gpu_input_batch.py:514-516`）。
   这就是 async 投机解码的**槽位先于内容**流水线。
3. **`pending_structured_output_tokens`**：如果上一步还有未归还的 placeholder，
   grammar bitmask 无法计算 → EngineCore 推迟 sampling（见 §3.5）。
4. **`next_decode_eligible_step`**：V2+PP+async 下，同一请求每 `pp_size` 步才能再
   decode 一次，对应 worker 侧 sampled-token broadcast 的 slot ring 节奏。
   RUNNING 循环里用 `current_step < next_decode_eligible_step` 跳过
   （`scheduler.py:794-798`）。

这里还有一处隐含依赖：父类 `_update_after_schedule` 已经把本步 token 加进
`num_computed_tokens`，AsyncScheduler 再把 placeholder 加上去。于是下一步
`schedule()` 里

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

（`scheduler.py:817-821`）中的 `+ placeholders` 正好把「已调度但尚未确认」的输出 token
credit 回去，**避免重复调度**。这是整个 async 调度器能自洽的核心一行。

### 4.3 `_update_request_with_output`：输出回来时归还 placeholder

```python
def _update_request_with_output(self, request, new_token_ids, is_stale=False):
    status_before_update = request.status
    num_new_tokens = len(new_token_ids)
    new_token_ids, stopped = super()._update_request_with_output(
        request, new_token_ids, is_stale
    )
    if not is_stale:
        request.num_output_placeholders -= num_new_tokens
        assert request.num_output_placeholders >= 0
    if status_before_update == RequestStatus.RUNNING:
        self.kv_cache_manager.cache_blocks(
            request, request.num_computed_tokens - request.num_output_placeholders
        )
    return new_token_ids, stopped
```

（`async_scheduler.py:59-80`）

- `num_new_tokens` 是在**父类裁剪之前**取的（`num_new_tokens = len(new_token_ids)`），
  因为父类遇到 stop 会 `del new_token_ids[num_new:]`（`scheduler.py:2694-2695`），
  而 placeholder 是按「本步承诺要产出多少」记的，必须按承诺数归还。
- `is_stale`（请求已被抢占）时不扣：抢占时 placeholder 已归零
  （`scheduler.py:1780`），再减会下溢（`async_scheduler.py:69-73` 注释）。
- `cache_blocks` 的入参是 `num_computed_tokens - num_output_placeholders`，
  即**只把已确认的 token 写进前缀缓存**，未确认的 spec token 不 cache。
  父类 `Scheduler` 在 `allocate_slots` 里已经做过一次 cache
  （`kv_cache_manager.py:614-623`，上限 `request.num_tokens`），AsyncScheduler
  这次补的是「输出确认后」的增量。

---

## 5. 输出回收：`update_from_output`

```text
EngineCore.step / step_with_batch_queue
└─ Scheduler.update_from_output(so, model_output)     scheduler.py:2203
   ├─ defer_block_free: processed_step_seq += 1; _drain_deferred_frees   scheduler.py:2223-2225
   ├─ KV load 失败/invalid block → 调整 computed tokens  scheduler.py:2235-2248
   ├─ for req_id, n in num_scheduled_tokens.items():    scheduler.py:2256
   │  ├─ num_in_flight_tokens -= n                      scheduler.py:2261
   │  ├─ num_stale_output_tokens -= n（stale 输出）      scheduler.py:2263-2266
   │  ├─ 已 finish 的请求跳过                            scheduler.py:2270-2278
   │  ├─ spec 拒绝回滚：num_computed_tokens -= rejected  scheduler.py:2292-2307
   │  ├─ _update_request_with_output(...)               scheduler.py:2345-2348
   │  │    └─ AsyncScheduler override                    async_scheduler.py:59
   │  ├─ structured output 校验                          scheduler.py:2365-2376
   │  ├─ stop → _handle_stopped_request / _free_request  scheduler.py:2402-2427
   │  └─ EngineCoreOutput(...)                          scheduler.py:2442-2468
   ├─ 队列清理：running / waiting / kv_holding_waiting   scheduler.py:2476-2483
   ├─ 错误请求 finish + KV/EC connector 更新             scheduler.py:2497-2519
   ├─ KV cache events publish                           scheduler.py:2555-2570
   └─ dict[client_index, EngineCoreOutputs]             scheduler.py:2574-2577
```

spec 拒绝回滚这段（`scheduler.py:2289-2307`）：

```python
num_draft_tokens = len(scheduled_spec_token_ids)
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = num_draft_tokens - num_accepted
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

`_update_after_schedule` 曾把 K 个 spec token 乐观地算进 `num_computed_tokens`，
这里把被拒绝的那部分减回去——**这就是「乐观记账 + 事后回滚」的完整闭环**。

请求结束时（`scheduler.py:2900-2930`）：`connector.request_finished` → 释放 encoder
cache → `finished_req_ids.add(req_id)` → 释放 KV block。`finished_req_ids` 会在
**下一次** `schedule()` 时进入 `SchedulerOutput`（`scheduler.py:1686`），
worker 的 `_update_states` 据此删除 persistent batch 里的行
（`gpu_model_runner.py:1186-1200`）。

---

## 6. 两步重叠的时序（async scheduling）

```text
engine step k                          engine step k+1
──────────────────────────────────────────────────────────────────────────
schedule()                             schedule()
  running: A(num_computed=100)           A 已有 1 个 placeholder
  → num_new_tokens=1                     → num_new_tokens = num_tokens_with_spec
  → allocate, num_scheduled_tokens=1        + 1(placeholder) - 101
  → _update_after_schedule:              → 若上一步输出还没回来，仍然能算对
      num_computed=101
      placeholders += 1 + K
      spec_token_ids = [-1]*K_next
execute_model(non_block) ──┐             execute_model(non_block)
                           │                        │
                     GPU 还在跑                       │
                           ↓                        │
update_from_output ────────┘             update_from_output
  num_in_flight -= 1                         ... 依次结算
  placeholders -= 实际 token 数
  spec 被拒的部分回滚 num_computed_tokens
```

要点：**scheduler 在 GPU 结果回来之前就已经决定并发出了下一步的 batch**。
worker 侧用 `prev_sampled_token_ids`（`gpu_model_runner.py:1740-1877`）把上一步
采样到的 token 直接 scatter 进本步 `input_ids` 的对应位置，不需要 CPU 往返。
这就是 `AsyncScheduler` 换来的「减少 GPU 空泡」，代价是 scheduler 侧计数暂时是乐观值。

（`step()` 路径里 `execute_model(non_block=True)` 之后紧跟 `future.result()`，
重叠主要体现在 `step_with_batch_queue` 的 batch queue；单卡 async 默认走后者，
见 §1.3。）

---

## 7. 关键不变量与易错点

1. **`num_computed_tokens` 在 `SchedulerOutput` 生成之后才推进**，且 AsyncScheduler
   还会额外加 placeholder；worker 永远按 `SchedulerOutput` 里的旧值取输入。
2. **`num_new_tokens` 公式里的 `+ num_output_placeholders` 不能删**：它是
   「已调度但未确认」token 的 credit，删掉就会把同一批输出重复调度。
3. **placeholder 归还按「承诺数」而非「裁剪后数」**（`async_scheduler.py:62-72`）。
4. **抢占时 placeholder 归零、in-flight 转 stale**（`scheduler.py:1776-1781`），
   stale 输出照常交付但不改计数（`scheduler.py:2263-2266,2281-2282`）。
5. **spec token 是两段式**：本步末写入 `[-1]*K` 占位（`async_scheduler.py:50`），
   下一步 schedule 消费槽位（`scheduler.py:977-993`），worker 采样时回填真实 id
   （`gpu_model_runner.py:3419-3423`）。
6. **`pending_structured_output_tokens` 会推迟 sampling**，只由 AsyncScheduler 设置。
7. **`defer_prefills` 只压 prefill，不压 decode**；WAITING 循环里遇到它直接 `break`，
   但 RUNNING 里已准入的 decode 继续跑。
8. **本步发生抢占则不再接纳 waiting**（`scheduler.py:1018`）。
9. **`allocate_slots` 失败时 RUNNING 用抢占重试，WAITING 直接 `break`**
   ——因为 waiting 里排在后面的是更新的请求，抢占它们没有收益。

常见误解：

| 误解 | 实际 |
|---|---|
| AsyncScheduler 有另一套 `schedule()` | 没有 override `schedule`，只 override 记账/输出两处 |
| async scheduling 只是 CUDA 异步拷贝 | 那是 `AsyncModelRunnerOutput`；AsyncScheduler 是**调度层面的乐观执行** |
| 开了 async 就走 `EngineCore.step` | 默认 `max_concurrent_batches=2`，走 `step_with_batch_queue` |
| placeholder 只在 decode 时加 | prefill chunk 会 `continue`；diffusion 只加 canvas token |
| `spec_token_ids` 里是真实 draft | 调度器写入的是 `[-1]*K` 占位，真实 id 由 worker 回填 |

---

## 8. 一页纸总结

```text
ZMQ ADD
  → process_input_sockets            core.py:1924   (IO 线程 preprocess)
  → input_queue.put_nowait           core.py:2031
  → run_busy_loop                    core.py:1612 / 2456
    → _process_input_queue           core.py:1638
      → _handle_client_request       core.py:1742
        → EngineCore.add_request     core.py:508
          → Scheduler.add_request    scheduler.py:2802
            → _enqueue_waiting_request   scheduler.py:2642
    → _process_engine_step           core.py:1669
      → step_fn()                    core.py:227  (step | step_with_batch_queue)
        → Scheduler.schedule         core.py:667 / 725 → scheduler.py:677
            budget → RUNNING loop → WAITING loop
            → allocate_slots         scheduler.py:892 / 1398
            → SchedulerOutput        scheduler.py:1673
            → _update_after_schedule scheduler.py:1727
                base: num_computed += n, num_in_flight += n
                async: placeholders += 1+K, spec_token_ids = [-1]*K
        → execute_model              core.py:668 / 727
        → update_from_output         core.py:681 / 783 → scheduler.py:2203
            in_flight -= n; spec 拒绝回滚; placeholders -= 实际数
            → cache_blocks (AsyncScheduler)   async_scheduler.py:76-79
        → output_queue
```

三句话：

1. **请求进入 scheduler 只入队，真正的调度发生在 `schedule()` 的 WAITING 循环准入那一刻。**
2. **AsyncScheduler 没有改调度算法，只改了两处记账：调度后加 placeholder，
   输出回来后按实际结果归还并回滚 spec 拒绝。**
3. **`num_new_tokens = num_tokens_with_spec + placeholders - num_computed_tokens`
   是 async 调度的自洽核心**；`step_with_batch_queue` 让下一步的 batch 在 GPU 结果
   回来之前就已发出。

---

## 附录 A：关键配置

| 配置 | 默认 | 作用 |
|---|---|---|
| `async_scheduling` | `None` → 解析为 True/False（`vllm/config/vllm.py:1668-1702`） | 决定用 `AsyncScheduler` 还是 `Scheduler`（`vllm/config/scheduler.py:231-239`） |
| `max_concurrent_batches` | 属性计算（`vllm/config/vllm.py:588-598`） | `>1` 时启用 `batch_queue`（`core.py:205-211`） |
| `max_num_batched_tokens` | 2048 | `input_budget` / `token_budget` 默认值 |
| `max_num_seqs` | 128 | `max_num_running_reqs`（`scheduler.py:130`） |
| `prefill_schedule_interval` | 1 | DP / 本地 prefill cadence（`scheduler.py:389-406`） |
| `num_speculative_tokens` | 0 | `num_spec_tokens`，placeholder 宽度（`scheduler.py:289`） |
| `use_v2_model_runner` | 环境变量或特性检查（`vllm/config/vllm.py:714-745`） | 打开 `next_decode_eligible_step` 与 `skip_drafts` |

## 附录 B：行号索引

```text
vllm/v1/engine/core.py
  508   EngineCore.add_request
  548   scheduler.add_request
  652   _should_throttle_prefills (base → False)
  657   EngineCore.step
  667   schedule() 调用（step 路径）
  668   execute_model(non_block=True)
  674   future.result()
  676   sample_tokens
  681   update_from_output
  698   step_with_batch_queue
  725   schedule() 调用（batch queue 路径）
  753   batch_queue.appendleft
  768   batch_queue.pop
  783   update_from_output
  1599  has_work
  1612  EngineCoreProc.run_busy_loop
  1638  _process_input_queue
  1669  _process_engine_step
  1742  _handle_client_request
  1924  process_input_sockets
  1993  ADD 分支 decode
  2031  input_queue.put_nowait
  2446  DPEngineCoreProc._should_throttle_prefills
  2456  DPEngineCoreProc.run_busy_loop
  2545  _has_global_unfinished_reqs
  vllm/v1/core/sched/scheduler.py
  677   schedule
  724   new_step_starts
  771-1004  RUNNING 循环
  890-958   allocate_slots + 抢占
  1017-1558 WAITING 循环
  1078-1224 前缀缓存 + connector
  1398  allocate_slots
  1462-1493 异步 KV load
  1495-1552 准入
  1673  SchedulerOutput
  1727  _update_after_schedule 调用
  1744  _preempt_request
  1789  Scheduler._update_after_schedule
  1866  _make_cached_request_data
  2172  get_grammar_bitmask
  2203  update_from_output
  2289-2307 spec 拒绝回滚
  2642  _enqueue_waiting_request
  2677  Scheduler._update_request_with_output
  2802  add_request
  2900  _free_request
  3361  _handle_blocked_waiting_request
  vllm/v1/core/sched/async_scheduler.py
  15-23    __init__
  25-57    _update_after_schedule
  59-80    _update_request_with_output
  vllm/v1/core/sched/output.py
  232   SchedulerOutput
  273   has_structured_output_requests
  277   pending_structured_output_tokens
  309   num_spec_tokens_to_schedule
  318   skip_drafts
  vllm/v1/worker/gpu_model_runner.py
  1176  _update_states
  1740  _prepare_input_ids
  1924  _prepare_inputs
  269   AsyncGPUModelRunnerOutput
  3906  execute_model
  4270  sample_tokens
  4505  AsyncGPUModelRunnerOutput(...)
  4520  set_async_sampled_token_ids
  vllm/v1/worker/gpu_input_batch.py
  496   update_req_spec_token_ids
  1038  update_async_output_token_ids
  1084  update_async_spec_token_ids
  vllm/v1/executor/uniproc_executor.py
  32-48 AsyncOutputFuture.result → get_output
```
