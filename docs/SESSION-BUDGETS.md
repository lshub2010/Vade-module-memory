# 会话与演进费用上限（FR-9.66，§7.9 第 5–8 项）

下面是可选的**限制性**策略，不是远程开关或付款授权。默认关闭。普通 `remember`、`recall`、`forget` 不依赖它，也不需要转录授权。不要为了调整召回而开启转录。

## 谁能接收

前提是配套的 Core、具备 `in_live_config_grant` 的 SDK、SQLite 存储、已配对且部署者原本就希望启用的演进实例。Core 的 `evolve.enabled`、`evolve.allow_transcript`、`evolve.allowlist` 和 Memory 的 `MEMORY_EVOLVE_ENABLED=1` 均须满足；模块必须在当前连接同时获得 `session.turn`、`session.closed` 授权。拒绝未配对实例、旧连接、失效授权和不完整快照。原始 `0.2.0+b01` 不支持此路径。

1. 在 **Core 进程**单独指定允许的实例。把占位符替换成独立核验过的模块 X25519 公钥原始 32 字节的 SHA-256（64 位小写十六进制），不是 Core 的指纹或私钥。

   ```bash
   export VADE_MEMORY_POLICY_PEER='com.example.memory#main@<完整模块公钥指纹>'
   export VADE_MEMORY_BUDGET_POLICY=1
   ```

2. 在 **Memory 进程**选择两层策略，重启这两个进程。可在同样环境执行 `python -m memory_module --check`，核对 `capabilities.config.properties` 包含下表五项。清单只声明能力，不授予权限。

   ```bash
   export MEMORY_EVOLVE_SESSION_POLICY=1
   export MEMORY_EVOLVE_BUDGET_POLICY=1
   ```

只需原来两项会话约束时，不设置两端的 `*_BUDGET_POLICY`。两键模块仍只收两键。五键模块不降为两键：未收到完整、有效且当前获准的限制前，保留基础存储收尾，不运行该事件的演进。仅声明预算或从普通 `[modules.*]` 配置填值不能启用此路径。

## 执行语义

Core 从当前有效 C-18 配置取值，在下一次授权会话事件前发送一个完整的 RFC-0018 `module/config` 通知。这里只说明消费端，不声称管理页面已支持每一个字段、远程已确认生效或首次配对已完成。配置值的来源仍是 C-18，不要把表中的传输字段手写进模块配置。

| C-18 键 | 通知中的整数 | 范围 | 当前进程如何收紧 |
|---|---|---|---|
| `evolve.flush_min_turns` | `flush_min_turns` | 2–20 | 取较大值；太短的会话不调摘要模型 |
| `evolve.session_char_limit` | `session_char_limit` | 600–20000 | 取较小值，只约束演进写入；不截掉用户记录 |
| `evolve.daily_token_budget` | `daily_llm_budget` | 0–1000000 | 0 代表不另加限制，不能解除已有有限上限；其他情况取较小的非零值 |
| `evolve.daily_budget_skills` | `daily_budget_skills` | 0–20 | 每个 UTC 日的提案数量取较小值；0 为禁止 |
| `evolve.session_budget_skills` | `session_budget_skills` | 0–3 | 每会话提案数量取较小值；0 为禁止 |

预算是当前工作进程已有的同一套计数器。复盘、会话摘要和技能生成共享模型用量；热更新、替换客户端、暂时退订或重新连接都不补回用量。已发生的请求不会被取消或退款，返回内容仍计入消耗，超过新上限后不重试、不因此发提案。超过模型预算时保留纯规则路径；超过提案数量时不排队。日预算于 UTC 午夜重置，会话次数不按日清空。

热更新只收紧，不放宽；若需放宽，先独立核对本地配置和已用额度，再安排维护窗口。当前计数在内存中，**跨进程重启、多实例不会汇总**，输入输出按本模块估算而非提供方账单；如需账单级硬上限，应另设提供方配额。不要靠重启规避预算。

离线回归：`python -m pytest tests/test_evolve_budget_policy.py tests/test_session_policy.py -q`。没有新 SDK 时，套接字来源验证用例会跳过；这不表示已经通过线上授权验收。
