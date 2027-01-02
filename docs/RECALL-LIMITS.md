# 调整召回上限，不必提供转录（FR-9.66，§7.9 第 2 项）

默认使用 Memory 本机设置。即使不运行演进模型，也可以单独接收 Core 传递的**更严格**召回上限。它不请求 `session.turn`、`session.closed`，不打开演进、不更改转录授权、不创建模型客户端。不要为了限制召回而启用转录。

### 本机设置与验证

```bash
export MEMORY_RECALL_K_MAX=2
export MEMORY_RECALL_TOKEN_LIMIT=400
python -m memory_module --standalone recall --args '{"query":"笔记"}'
```

独立模式只读取本机配置。工具参数 `k` 仍须为 1–20 的整数，省略时默认为 5。配置上限低于参数值或默认值时只取允许的条数，不因合法的请求偏大而拒绝。输出按完整 JSON 的 UTF-8 字节计费，不等同于模型提供方的分词或计费。更改上限不会删除已有记忆。

### 预算包含什么

按 `len(json.dumps(result, ensure_ascii=False).encode("utf-8"))` 核算整个 `{items, count}`，
包括 JSON 转义、默认空格、历史链接和每条记忆的所有返回字段。有效上限为设置值与 60 KiB
中的较小者；后者为 C-01 的消息外层预留空间。这个规则只作用于 `recall`，不改变会话注入或演进预算。

普通记忆只会截短返回副本，取能完整放下的最长码点前缀，去掉末尾空白，再加计费的 `…`。
如果只能放省略号，或者 lesson 的四段正文、证据和元数据无法一起放下，就跳过该条，继续
检查已经选出的前 `k` 个候选。没有符合条件的记录时返回 `{"items": [], "count": 0}`，
未返回的记录不会增加命中次数。没有召回不等于原记录不存在。

默认 800 单位一般能容纳短教训，如「当检查任务时，查看清单；注意：别把空清单当失败；
验证：核对条数」和短证据，但不能保证容纳 500 字的中文教训。需要长文时先核对本机上限、
受管上限与标签、证据大小，或由管理员按 ID 读取详情。调高 `k` 不能放宽字节预算。

### 可选：让已配对的实例接收限制

这需要配套的 Core 和支持 `vade_sdk.transport.in_authenticated_config` 的 SDK，不是原始 `0.2.0+b01` 的能力；不要只看版本号。先确认模块已与正确的 Core 配对，并用独立渠道核对该实例公钥。所有开关默认关闭。

1. **Core 进程**指定实际模块 ID、实例 ID 和模块 X25519 公钥原始 32 字节的 SHA-256（64 位小写十六进制）。不要填私钥、Core 自己的指纹或指纹缩写。例如：

   ```bash
   export VADE_MEMORY_RECALL_PEER='com.example.memory#main@<完整模块公钥指纹>'
   ```

   在 Core 的有效 C-18 配置设置两个数值。这不是 `[modules.*]` 覆写项：

   ```toml
   [memory]
   recall_k_max = 2
   recall_token_limit = 400
   ```

2. **Memory 进程**启用 `MEMORY_RECALL_POLICY=1`，然后检查清单：

   ```bash
   export MEMORY_RECALL_POLICY=1
   python -m memory_module --check
   ```

   `capabilities.config.properties` 必须有 `recall_k_max`（1–20）和 `recall_unit_limit`（200–2000）。第二项是 C-18 `memory.recall_token_limit` 在 RFC-0018 通知中的整数名称；通用的凭据字段拦截规则不变。两者必须同一通知完整送达，不接收单键或混合其他选项的配置。

3. 启动这两个进程，按原有方式用已配对身份连接。每次重连都要重新收到当前注册连接的有效快照。没有收到时，选择此模式的 **联网 `recall` 返回 `UNAVAILABLE`**；`remember`、`forget` 和本机独立模式不因此停用。请核对两端开关、SDK、实例指纹、两个值的范围和有效来源，无需修改转录策略。

每次有效通知从下一次 `recall` 起生效，各项取已有上限与本次上限中的较小值。改大设置、重放旧通知或重连都不能放宽当前进程已收紧的限额。确需提高时，请由管理员复核两端设置后重启 Memory。通知没有远端 ACK；发送成功不代表每个界面均支持编辑，也不能代替实测结果。

### 查看历史与替代关系（AC-24）

默认的 `recall` 仍只显示当前版本。需要追溯时显式请求：

```bash
python -m memory_module --standalone recall --args '{"query":"笔记","include_superseded":true}'
```

历史结果用 `status` 区分 `active` 和 `superseded`。`supersedes` 是本条替代的直接前任 ID 数组；若直接后继也在本次结果中，`superseded_by` 会给出其 ID。只显示同一页实际返回的记录之间的关系，不补查其他会话、命名空间或被预算裁掉的条目。看不到指针不代表没有历史版本。条数、完整 JSON 字节预算与传输字节限制照常生效。

管理端走 C-16 私有接口，不由模型调用。暂存候选的目标层是 `global`，状态仍是 `staging`，不会因此进入 `recall`。`memory/admin_get` 的正式结果为顶层条目字段与不含正文的 `chain`（前后版本，不含本条）；`supersedes` 仅指直接前任。只在整条回复有余量时附带旧版嵌套 `item`，新客户端应读取顶层字段。旧版数据库无需迁移。

回归：`python -m pytest tests/test_recall_policy.py tests/test_recall_budget.py tests/test_tools.py tests/test_admin_rpc.py -q`。没有 SDK 的环境只执行本机测试，不能据此声称受管模式通过鉴权验收。
