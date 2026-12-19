# Coding Agent

一个纯 Python、可断点续跑、可离线重放、可审计的编程 Bug 修复 Agent。

它只通过 5 个受约束的 ACI 工具读写隔离工作区，把工具调用、副作用分级调度、写前检查点、崩溃对账、人工审批、断点续跑、确定性回放与 KV Cache 观测串成一条可演示的闭环。运行时只依赖 Python 标准库；测试只额外需要 pytest。

## 环境要求

- Python 3.10+（已在 CPython 3.12.4 验证）
- 运行时无第三方依赖，仅使用标准库与本仓库内的 `agent_runtime`
- 测试依赖 `pytest`（见 `requirements.txt`）
- 真实模型模式需要任意 OpenAI-compatible `/chat/completions` 服务

## 仓库结构

```text
.
├── coding_agent/            # 主包：agent 循环、工具、检查点、回放、LLM 客户端
│   ├── tools/               # 5 个 ACI 工具与常驻 warm pytest worker
│   ├── fixtures/mini_billing/  # 脱敏测试夹具
│   └── tests/               # 离线单测
├── agent_runtime/           # 仅保留 coding agent 依赖的恢复底座子集
├── scripts/                 # CLI、重放、基准脚本
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

运行时目录 `runtime/` 与 `.tmp/` 不会提交；真实 `.env` 已被 `.gitignore` 忽略。

## 快速开始

以下示例为 Windows PowerShell；其他平台将 `./.venv/Scripts/python.exe` 换成 `.venv/bin/python` 即可。PowerShell 的 `&` 是调用运算符；在 cmd.exe 中请去掉行首的 `&`。

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
$py = "./.venv/Scripts/python.exe"
```

### 1. 离线 Mock 一键闭环

```powershell
$rt = ".tmp\demo"
& $py -X utf8 -B scripts/run_coding_agent.py start --llm mock --runtime-root $rt --task-id demo
& $py -X utf8 -B scripts/run_coding_agent.py confirm demo --approve --comment "同意" --runtime-root $rt
& $py -X utf8 -B scripts/replay_coding_run.py --task-id demo --runtime-root $rt --format text
```

`start` 会复制 `coding_agent/fixtures/mini_billing` 到隔离工作区，以 MockLLM 跑完搜索、读取、两次 patch、pytest、submit，停在 `waiting_confirm`。`confirm --approve` 批准后落盘最终 diff；`replay` 只读 SQLite，逐帧展示思考、工具输入、记录的工具输出、时序与 KV Cache 指标，不触碰工作区。`--format json` 输出同一份 `ReplayReport`。

### 2. 云端模型（OpenAI-compatible）

先复制配置模板，并把占位值替换成你自己的值：

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入 OPENAI_BASE_URL、OPENAI_API_KEY、OPENAI_MODEL 等
```

也可以不写 `.env`，直接用环境变量；或用 `CODING_AGENT_ENV_FILE` 指定其他 env 文件。支持模型覆盖变量 `CODING_AGENT_LLM_MODEL` / `OPENAI_MODEL` / `LLM_QWEN_MAX`，以及 `--model` 参数。

```powershell
& $py -X utf8 -B scripts/run_coding_agent.py start --llm live `
  --runtime-root runtime/coding_app --task-id smoke-live-001 `
  --source coding_agent/fixtures/mini_billing `
  --issue "修复 mini_billing 中满减边界和金额格式化的两个 Bug，并确保测试全部通过。"

& $py -X utf8 -B scripts/run_coding_agent.py confirm smoke-live-001 --approve --comment "同意提交" --runtime-root runtime/coding_app
& $py -X utf8 -B scripts/replay_coding_run.py --task-id smoke-live-001 --runtime-root runtime/coding_app --format text
```

真实 API 调用会产生费用；未经确认的 `submit_fix` 不会直接完成，必须显式 `confirm --approve`。`--reject --comment "反馈"` 会把反馈写回上下文并转入 `running`，之后用 `resume` 继续；评论为 `取消` 时任务转为 `cancelled`。

### 3. 接入外部开源仓库（PowerShell 示例）

以 `SWE-agent/test-repo` 为例（克隆只在本地进行，不随仓库分发）：

```powershell
New-Item -ItemType Directory -Force runtime/coding_app/repos | Out-Null
git clone https://github.com/SWE-agent/test-repo runtime/coding_app/repos/test-repo
& $py -X utf8 -B scripts/run_coding_agent.py start --llm live `
  --source runtime/coding_app/repos/test-repo --task-id swe-test-001 `
  --issue "根据 Issue 描述定位并修复 bug，运行相关测试验证后再 submit_fix。"
```

- Runner 会把 `--source` 复制到 `runtime/coding_app/workspaces/<task_id>/`；只读母本不会被修改，工作区可回滚。
- `run_pytest` 使用当前解释器在副本目录执行；目标仓库的测试依赖需要事先可导入。
- 失败时可 `resume`（租约过期且没有 `manual_required` 冲突时）；真实模型耗时与成功率取决于网络、仓库环境与上下文长度。
- 工作区隔离、写前快照与精确字符串补丁都只作用于 `runtime/` 下的副本，原仓库不会被默认工具修改。

## 架构

```text
 scripts/run_coding_agent.py            scripts/replay_coding_run.py
   start / resume / confirm / replay       --format text|json
            │                                      ▲
            ▼                                      │
 ┌──────────────────────────────────────────────────────────┐
 │ coding_agent/runner.py   CodingTaskRunner                │
 │  runtime/coding_app/checkpoints.sqlite3 + workspaces/... │
 └────────────┬─────────────────────────────────────────────┘
              │
 ┌────────────▼──────────────┐   ┌──────────────────────────┐
 │ agent.py CodingAgentLoop   │◄──│ llm.py LLMClient/MockLLM │
 │ cursor_state + step_attempt│   │ normalize_usage (KV)     │
 └──────┬───────────┬────────┘   └──────────────────────────┘
        │           │
 ┌──────▼─────┐ ┌───▼─────────────┐ ┌──────────────────────┐
 │dispatcher.py│ │tools/ 5 个 ACI 工具│ │checkpoints.py        │
 │副作用分级并发│ │read/search/patch │ │CodingCheckpointHook  │
 │+串行屏障    │ │pytest/submit     │ │+CodingRecoveryService│
 └────────────┘ └──────────────────┘ └──────────────────────┘
        │                 │                    │
        └─────────────────┴────────────────────┘
              agent_runtime/: SQLite WAL 三表底座
              task_runs / step_attempts / action_checkpoints
```

SQLite 运行态使用 `task_runs`、`step_attempts`、`action_checkpoints` 三张表；配置默认落盘在 `runtime/coding_app/checkpoints.sqlite3`，工作区在 `runtime/coding_app/workspaces/<task_id>/`。打开 `CODING_AGENT_RUNTIME_DIR` 可覆盖运行态根目录。

## 核心机制

### ACI 5 工具与路径围栏

- `read_file`：UTF-8（`errors="replace"`）、带行号、单次硬上限 200 行、截断给下一段区间。
- `search_code`：优先系统 `rg`，无则纯 Python `pathlib + re` 降级；跳过 `.git`、`__pycache__`、`.venv*`、`node_modules` 与二进制文件。
- `apply_patch`：`old_str` 唯一精确匹配，0 次 `PATCH_NOT_FOUND`，多次 `PATCH_AMBIGUOUS` 且绝不写入；成功写入走 `CheckpointHook` 并返回 `meta.checkpoint_id`；写入 `.py` 后立刻 `ast.parse()`，返回 `data.syntax_check`（语法错误仍保留写入与有效 checkpoint，可回滚；hint 提醒先修语法再跑测试）。
- `run_pytest`：默认 `WarmPytestWorker` 常驻子进程（复用 Python/pytest、每轮清理 workspace 内的 `sys.modules` 与缓存、超时自动 kill 并回退 `subprocess.run`）；`fail_fast=True` 追加 `-x`；`extra_args` 只允许白名单安全项；返回 `data.runner_mode`。
- `submit_fix`：`compute_workspace_diff()` 对比工作区/母本（忽略 VCS/缓存/构建产物，不依赖外部 diff 工具）；`requires_confirm=True` 并返回 pending diff。

所有工具返回统一 `ToolResult.to_dict()` 的 7 键结构（`ok/tool/data/error/hint/meta/timing_ms`）；`safe_resolve` 拦截 NUL、绝对路径、盘符/UNC、`..`、外部 symlink/junction 与 Windows 保留设备名等越界写法。

### 分级并发调度

`dispatcher.py` 把连续的只读调用（`read_file` / `search_code` / `run_pytest`）打包并发，按原调用顺序收集结果；`LOCAL_REVERSIBLE`（`apply_patch`）与 `EXTERNAL_IRREVERSIBLE`（`submit_fix`）是串行屏障。未知工具、缺参、handler 异常都包装为 `ToolResult.failure(...)`。

### 检查点、崩溃回滚与人工审批

- 写前保存原字节与 SHA-256；`PHONE_CHECKPOINT_TEST_FAULT=after_execute` 可用于在「文件已改、after 快照未提交」的窗口注入崩溃。
- after_execute 前将 `expected_after` 写入 pending 行，用于区分自身中断与外部人工修改。
- `resume()` 先对账 stale checkpoint：before 相同 → aborted；等于 expected_after → 原子回滚并 rolled_back 后重试；既非 before 也非 expected_after → `manual_required`，绝不覆盖。
- `waiting_confirm` 的批准、拒绝、取消都是持久化状态；新 runner 实例也能恢复并完成。

### 确定性离线重放

`replay_task(runtime_root, task_id)` 只读 SQLite 与检查点记录，不调用 LLM、不实例化工具、不写工作区。`ReplayReport` 逐帧给出 step、thought、工具名/入参、记录的 `tool_output`、error_code、checkpoint_id、timing_ms、`llm_usage`，并验证步序连续、current step 一致与成功 `apply_patch` 的 checkpoint 合法。

### KV Cache 与前缀稳定性

- `normalize_usage()` 统一解析 `prompt_tokens_details.cached_tokens` → `prompt_cache_hit_tokens` → `cache_read_input_tokens`，区分 `0` 与 `None`；每步落盘到 `timing_json.llm_usage`。
- `ReplayReport` / `report_to_json()` 汇总 `total_prompt_tokens`、`total_completion_tokens`、`total_cached_tokens`、`cache_reported_steps`、`overall_cache_hit_rate`；文本回放显示逐帧 `tokens` 行。
- `SYSTEM_PROMPT` 是静态常量（不含时间戳/UUID/step/Repo Map）；5 个工具 Schema 顺序固定为 `read_file → search_code → apply_patch → run_pytest → submit_fix` 且返回防御性深拷贝；消息字段顺序在落盘/resume 后保持稳定。
- `compact_messages()` 采用阶梯式批量压缩：超过上限时回到约一半水位，只保留最近完整轮次，避免每轮滑动窗口反复打穿 KV Cache。
- 启动预取 `build_repo_map()` 把文件路径、顶层 class、def/async def 签名附在初始 user 消息中（不放进 `SYSTEM_PROMPT`），只随第一次请求发送并随 cursor state 持久化。

### LLM 客户端

`OpenAICompatibleLLMClient` 使用 `http.client.HTTPConnection/HTTPSConnection` 做线程安全的长连接复用；支持自定义端口、路径前缀与环境代理（CONNECT 隧道）。服务端空闲断连时只对连接层异常关闭重连并重试一次，4xx/5xx 不重试。`MockLLM` 与 `mock_usage_sequence()` 提供完全离线、确定性的演示与测试。


### 外部开源仓库适配（阶段 6）

- `DEFAULT_IGNORE_PATTERNS` 扩展到 `.git/.hg/.svn`、`.venv*`、`venv`、`node_modules`、`__pycache__`、`.pytest_cache/.mypy_cache/.ruff_cache`、`build`、`dist`、`*.egg-info`、`.tox`、`.nox`、`htmlcov` 等；`prepare_workspace`/`create_workspace`、`compute_workspace_diff()` 与 `submit_fix` 共用它，所以母本的 `.git` 与缓存不会被误报成删除；Windows 下覆盖/删除只读文件也做了处理。
- `run_pytest` 与 `WarmPytestWorker` 自动检测 `<workspace>/src`：存在时将 `[<workspace>/src, <workspace>]` 放在 `sys.path` 最前，subprocess 路径同步以 `PYTHONPATH` 前缀注入并保留原有环境；worker 每轮清理 workspace 与 src 下的模块并恢复 `sys.path`/cwd。
- pytest `exit_code=2`（collection error，例如 SyntaxError / ImportError）与 `exit_code=5`（未收集到测试）仍返回 `ok=True` 与裁剪 tail，并在 hint 中给出修复或检查 target 的指导；不会当成工具执行错误或触发 worker 重启。

## 实测性能基准

以下为本机（Windows，CPython 3.12.4）上用 `scripts/bench_coding_tools.py` 在 `mini_billing` 工作区副本的实测；50 samples / 3 warmups，单位 ms，数值会随主机负载与文件缓存波动。

| operation | cold_ms | mean_ms | p50_ms | p95_ms |
| --- | ---: | ---: | ---: | ---: |
| `read_file` | 3.344 | 2.358 | 2.162 | 4.314 |
| `search_code` | 69.529 | 10.640 | 10.585 | 12.989 |
| `apply_patch.total` | 34.220 | 33.684 | 32.770 | 41.662 |
| `apply_patch.checkpoint_io` | 32.010 | 31.405 | 30.376 | 38.518 |
| `raw_write` | 0.905 | 0.487 | 0.457 | 0.867 |

`run_pytest` 在 `mini_billing` 上的冷/热对比：`subprocess cold` wall 2723.732 ms；`warm_worker first`（含 Python/pytest 启动）2861.714 ms；`warm_worker hot` 447.135 ms，相对 cold 约 **6.09x**。热执行复用解释器与 pytest，但仍会在每轮清理 workspace 内的模块缓存。


### 真实云端运行 A/B 与外部仓库实测

以下为实际 `--llm live` 运行记录（任务运行态未随仓库分发）：

**mini_billing A/B 提速对比**

| 任务 | 步数 | 端到端耗时 | run_pytest | Prompt tokens | KV Cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mini-live-002` | 5 | 6.90 s | 2.52 s | 15,145 | 79.41% |
| `mini-live-003` | 4 | 5.25 s | 1.63 s | 12,454 | 峰值 93.98% |

- 端到端提速 **23.9%**；Prompt tokens 下降 **17.8%**。

**外部开源仓库真题：`SWE-agent/test-repo` / `swe-test-001`**

- 8 步，总耗时 **8.72 s**；准确修复 `src/testpkg/missing_colon.py` 与 `tests/missing_colon.py`。
- `run_pytest` 从首次 **2,218 ms** 降至热执行 **360 ms**（**6.1x**）。
- 全局 KV Cache 命中率 **85.06%**（峰值 **92.80%**）。
- 离线重放 `consistent=True`。

## 测试

```powershell
& $py -X utf8 -B -m pytest coding_agent/tests -q -p no:cacheprovider -rs
```

当前基线：`121 passed, 1 skipped`（含阶段 6 外部仓库适配 7 项；跳过项是 Windows 上无创建文件符号链接权限的兼容性用例）。全部单测离线，不发起真实外网 API 请求。测试中出现的 key 名称与 `test-key` 等均为占位值，没有真实凭据。

## 隐私与安全

- 不要提交 `.env`；`.gitignore` 已忽略 `.env`、虚拟环境、`runtime/`、`.tmp/` 与运行态数据库/日志。
- `.env.example` 只包含变量名与占位说明。
- 路径围栏拦截 `..`、绝对路径、外部 symlink/junction 与 Windows 保留名；默认只写入复制出的工作区。
- 检查点、事件与回放均在本地 SQLite 中；不要将含你真实任务内容的 `runtime/` 上传。

## License

MIT。见 `LICENSE`。
