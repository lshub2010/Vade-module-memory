# memory module

[主项目](https://github.com/lshub2010/Vade) · [配对与部署](https://github.com/lshub2010/Vade/blob/dev_gingshan/docs/DEPLOYMENT.zh-CN.md) · [下载与校验](https://github.com/lshub2010/Vade/releases)

本分支面向 **Vade 0.10.0**。安装同次构建的 `vade-sdk==0.10.0` 和
`memory-module==1.0.0+sdk0100`，再运行 `python -m memory_module --check` 核对清单。
清单中的模块功能版本仍为 `1.0.0`。连接 Core 还需要匹配的协议库和 SDK 的 `core` 可选依赖。

Vade 的**过程记忆**：存得住（两层、去重、冲突不覆盖、超限淘汰、重启不丢）与查得回（语义召回）。
不是知识库（D37）——人工整理的沉淀知识走外置 MCP 知识库，这里只存模型与 evolver 产生的东西。

- 工具：`remember` / `recall` / `forget`
- 存储：SQLite WAL（`data/memory.db`）+ 内存向量索引
- Embedding：OpenAI 兼容 HTTP，或内置确定性 hashed bag-of-words（离线/自测）
- 私有 RPC：`memory/read_session` + 六个 `memory/admin_*`
- 契约：[`schema/memory.schema.json`](schema/memory.schema.json)（C-12）、[`schema/memory-admin.json`](schema/memory-admin.json)（C-16）

本模块独立开发、测试和部署。业务实现只在本仓，跨模块协作由 Core 路由，不直接调用其他模块。
`--check` 是本地清单检查，不证明联网或审批已通过；`--standalone` **不经过 Core 审批**，仅对受信输入使用。

## 工具

| 工具 | 参数 | risk | timeout | 说明 |
|---|---|---|---|---|
| `remember` | `text, tags=[], scope="global", namespace="user:default"` | low | 15s | 内容哈希去重；显式写入 `importance=5`、`confidence=1` |
| `recall` | `query, k=5, namespace="", include_session=false, include_superseded=false` | low | 15s | 余弦相似度；默认只查 global；单次受 `recall_token_limit` 限制 |
| `forget` | `id` | **high** | 10s | 软删 + `archive(reason='forget')`；不存在返回 `NOT_FOUND` |

`forget` 将记忆移出可召回集合并归档。它在清单中标为 `high`，联机调用须经人工审批。

约束：

- 单条 `text` ≤ 8192 个 Unicode 码点（不是 8 KiB）（超过 `PAYLOAD_TOO_LARGE`）；`tags` ≤ 16 个、每个 ≤ 32 字；
  `k ∈ [1, 20]`（上限还受 `memory.recall_k_max` 约束）。
- `scope ∈ {global, session}`。`namespace` 只在 `global` 下有效；
  正则 `^[a-z0-9][a-z0-9:_-]{0,63}$`，默认 `user:default`。
- **工具参数里没有 `session_id`**。`scope="session"` 时由 core 通过 `ctx.session_id`
  注入；模型直接传 `session_id` 会被 manifest 的 `additionalProperties:false` 拒绝。

`recall` 按 Core 读取的完整 `{items, count}` JSON（含默认分隔空格、转义、标签、证据与可见历史关系）
计费，每个 UTF-8 字节计 1 个预算单位，另设 60 KiB 返回值上限给协议封装留余量。这不是供应商
分词或账单，不改变会话注入的字符预算或演进记账。普通条目可截短返回副本，须容得下非空正文
和计费的省略号；lesson 的四段正文与证据不可拆。放不下的条目跳过，继续尝试本次排序中的
后续条目。只给返回的记忆计命中；`count` 是实际条数，可能为 0。库内正文不变。
详见[预算、受管模式与历史查询](docs/RECALL-LIMITS.md)。

## 两层记忆（D40）

| | `session` | `global` |
|---|---|---|
| 分区 | `session_id`（core 注入，模型不可伪造） | `namespace` |
| 写入 | evolver（M4b）+ 显式 `remember(scope="session")` | `remember` + evolver 晋升 |
| 读取 | core 直接注入 prompt（`memory/read_session`），不走 `recall` | `recall` 检索 |
| 生命周期 | `session.closed` 后 +7 天 TTL | 永久，受 5000 条配额 |
| 上限 | ≤200 条 **且** ≤ 字符预算（双闸） | 5000 条，按 score 淘汰 |

**注入是按预算的，不是全量**（AMEND-19/D79）：`memory/read_session` 按
`importance × recency` 降序取条目，累计字符到 `memory.session_inject_char_limit`
即停。被裁掉的条目仍可用 `recall(include_session=true)` 捞到。

**写侧字符闸**：`memory.session_inject_char_limit` 同时是显式 `remember` 的写预算；
C-18 把 evolver 的写预算单独定义为 `evolve.session_char_limit`，若部署时提供了
`EVOLVE_SESSION_CHAR_LIMIT`，写侧用后者（0/未设 = 跟随注入预算）。超过字符闸或
200 条上限返回 **`MEMORY_FULL`**（可重试；evolver 当轮应合并/淘汰后重试），
与「真的满了」的 `OVERLOADED` 区分。等于上限可写，超过上限的这一次即拒绝；
重复记住相同内容保持幂等。演进写入最多重试一次：按评分从同一会话内选择必要数量的
`source=evolve` 条目做可恢复归档，与新写入同一事务提交；保留显式记忆，空间不足时仍报告满额。

Core 的 32 位小写十六进制会话标识只从受信任的 ctx、私有 RPC 和事件入口接收。
存储继续使用 C-12 的 26 位 Crockford 键，保留前缀 01 编码全部 128 位；标准 ULID
前缀 00 原样保留。内部保留标识不能直接作为外部 ID 传入；管理面及技能来源恢复为
Core 原始值。忘记会话条目同样要求当前会话与条目匹配。

## 去重、冲突、淘汰

- `content_hash = sha256(layer + "\0" + session_id + "\0" + namespace + "\0" + normalized_text)`；
  `normalized_text` 只做 `strip()` + 连续空白折叠。v1 **不做语义去重**（语义合并是
  M4b consolidate 的事，且只合并不删原文）。
- 唯一键 `UNIQUE(layer, session_id, namespace, content_hash)`。**必须带 `session_id`**：
  否则 A/B 两个会话写同一句话会命中同一行，B 读到 A 的记忆，两个会话的配额也会合并。
  `session_id` 用 `NOT NULL DEFAULT ''` 而不是 NULL——SQLite 的 UNIQUE 认为 NULL 互不相等，
  global 层的去重会整个失效。
- 冲突不覆盖：`supersede(old, new)` 给旧条写 `superseded_by`、新条写 `supersedes`；
  默认 `recall` 不返回旧条；`include_superseded=true` 时返回本页可见版本间的直接关系，不保证整条链都能放下。
- 评分（D44）：

  ```
  score = 0.45*importance + 0.30*exp(-(now-created_at)/30d)
        + 0.20*log1p(hit_count) - 1.00*(superseded_by IS NOT NULL)
  ```

- 超 `global_capacity` 时先按 score 升序淘汰到 90% 水位，淘汰行写
  `archive(reason='quota')`，**不物理删除**。`source='user'` 没有豁免——用户记忆
  `importance=5`，实际很难被淘汰，但库不能只进不出。
- 物理删除只有两个来源：`forget`（`deleted_at` 后 7 天清理）与 session TTL 到期。
  TTL 删除**不写 archive**。

## 私有 RPC（不进工具表）

| 方法 | 入参 | 出参 |
|---|---|---|
| `memory/read_session` | `{session_id, limit}` | `{items:[{id,text,tags,created_at}]}` |
| `memory/admin_list` | `{layer?, namespace?, status?, from?, to?, q?, limit=50, cursor?}` | `{items:[...], next_cursor}` |
| `memory/admin_get` | `{id}` | 顶层条目字段与 `chain:[{id,status,created_at}]`；空间允许才附兼容别名 `item` |
| `memory/admin_promote` | `{id, by}` | `{ok, id}`，写 `promoted_by="admin:<name>"` |
| `memory/admin_archive` | `{id, reason, by}` | `{ok}`，软归档 |
| `memory/admin_restore` | `{id, by}` | `{ok}`，`archived → active` |
| `memory/admin_stats` | `{}` | `{global_count, global_limit, staging_count, archived_count, oldest_at, evolve?}` —— `evolve` 是 RFC-0017 的只读连接状态，绝不返回密钥 |

`read_session`、`admin_list` 和 `admin_get` 的序列化结果另受 **60 KiB** 单帧预算限制。
`read_session` 只取可完整容纳的前几条，不切断一条记录；`admin_list` 可能少于请求的
`limit`，继续翻页须原样传回实际返回的 `next_cursor`，不能按条数自算偏移。
一条也放不下或详情超限时返回 `PAYLOAD_TOO_LARGE`，不丢条目、不改库。

三条硬约束：

1. **不做权限判断**：只有 core 能连模块（FR-5.7），角色在 core 侧判。
2. **不返回原文对话**：只有记忆正文与 `session_id` 指针，没有 `user_text` /
   `assistant_text`（§7.9 隐私边界）。
3. **没有编辑 RPC**：改内容 = `archive` 旧条 + `remember` 新条，`supersedes` 链保留溯源。

`admin_list` 的 `q` 是 SQLite `LIKE`（`text` 与 `tags`），**不走向量**：管理面要的是
“我大概记得有这句”，向量会让翻页不可预测且每页重算 embedding。

## 配置

权威定义在 design §7.9.1 / C-18。模块只读下列环境变量（名字映射到 `core.toml` 键；
默认值与 C-18 一致）：

| 环境变量 | `core.toml` 键 | 默认 |
|---|---|---|
| `MEMORY_GLOBAL_CAPACITY` | `memory.global_capacity` | 5000 |
| `MEMORY_SESSION_CAPACITY` | `memory.session_capacity` | 200 |
| `MEMORY_SESSION_INJECT_CHAR_LIMIT` | `memory.session_inject_char_limit` | 4200 |
| `EVOLVE_SESSION_CHAR_LIMIT` | `evolve.session_char_limit`（写侧；0=跟随注入） | 0 |
| `MEMORY_RECALL_K_MAX` | `memory.recall_k_max` | 20 |
| `MEMORY_RECALL_TOKEN_LIMIT` | `memory.recall_token_limit` | 800 |
| `MEMORY_TTL_DAYS` | `memory.ttl_days` | 7 |
| `MEMORY_EMBEDDING_MODEL` | `memory.embedding_model` | `""`（内置 `local-hash-v1`） |
| `MEMORY_EMBEDDING_DIM` | `memory.embedding_dim` | 1536 |
| `MEMORY_DATA_DIR` / `VADE_DATA_DIR` | 部署路径（非 C-18 键） | `data` |

Embedding 额外变量（模块自治，core 不代管）：

| 变量 | 说明 |
|---|---|
| `MEMORY_EMBEDDING_BASE_URL` | 设了就走 OpenAI 兼容 `POST {base_url}/embeddings`；不设走本地 hash |
| `MEMORY_API_KEY_ENV` | **环境变量名**，默认 `MEMORY_API_KEY`；模块不接收字面量密钥 |
| `MEMORY_EMBEDDING_TIMEOUT_S` | 默认 10s，仅 429/5xx 重试 1 次 |

维度/模型写进 `meta` 表。启动时与配置不一致 → **拒绝启动**，报错包含库里的
`dim/model` 与配置值；不会静默重算向量（那会写坏库）。换模型/维度必须重建数据库。

## 运行

```bash
PYTHONPATH=src python -m memory_module --self-test          # 无 core、无网络、无密钥

PYTHONPATH=src python -m memory_module --standalone remember \
  --args '{"text":"用户偏好深色主题","tags":["pref"]}'
PYTHONPATH=src python -m memory_module --standalone recall \
  --args '{"query":"界面主题","k":3}'
PYTHONPATH=src python -m memory_module --standalone forget \
  --args '{"id":"<上一步的 id>"}'

# 私有 RPC 也可独立调试（core 不在时）
PYTHONPATH=src python -m memory_module --rpc memory/admin_stats --args '{}'
PYTHONPATH=src python -m memory_module --event session.closed \
  --args '{"session_id":"01..."}'
```

连接 Core 还需要同构建、同平台的 C-01 绑定目录（`vade_protocol.py` 与配套原生库）在 `PYTHONPATH`。
先将**本实例**公钥加入 Core 白名单，妥善保存对应的 `MODULE_KEY_PATH`；设置可信的 `CORE_PUBLIC_KEY`
（Noise 公钥，64 位十六进制）及 `VADE_CORE_URL`（证书受信、主机名匹配的 `wss://` 地址）。
不要用浏览器配对码、管理员令牌或 TLS 指纹替代公钥。

```bash
# 在本模块独立仓内用自己的 Python 3.12 虚拟环境。../wheels 只放一个
# 经校验且符合 pyproject.toml 版本约束的 SDK wheel，不能用 Core 的 venv。
python -m pip install ../wheels/vade_sdk-*.whl -e '.[core]'
python -m pip check
python -m pip install pytest pytest-asyncio jsonschema
python -m memory_module --check
python -m memory_module --core "${VADE_CORE_URL:?}"
```

`--standalone` 的 `remember(scope="session")` 不会成功：没有 core 注入 `session_id`
时返回 `PERMISSION_DENIED`。这是有意的 fail-closed。

## 测试

```bash
python -m pytest tests -q -rs
```

CI 分开验证无 SDK 的本机路径、兼容 SDK（`v0.2.0-beta.1`）和固定 Core / SDK 源码组合。
兼容 SDK 不提供已授权事件生命周期，验证普通记忆及禁用演进的降级行为；配套源码任务不允许跳过。
目前 CI 取 Core #46 的可检出提交 `88b1812a`；本地协调候选以 Core `eacc1c88` 的源码树
`e7d155da` 和打戳后的 SDK `0.8.0+b00` 另验，二者不是同一构建。正式发布前须确认配套提交
与实际发布制品；不要只改源码中的 `0.2.*` 依赖来假装完成联调。

覆盖：去重、两层隔离（两个会话同句两条）、重启后顺序/分数一致、supersedes、
session TTL、`session.closed` 从关闭时刻起算 7 天、`MEMORY_FULL` 双闸、配额淘汰到
archive、`read_session` 预算与 `recall` 捞回被裁条目、lesson evidence、管理面分页/
统计/晋升/归档/恢复、无原文对话字段、维度/模型不一致拒绝启动、embedding 失败无残留。

## Docker

在**本模块仓库根目录**构建，不依赖 Core 的源码树。使用全新的 `dist/container`，只放一个
满足 `pyproject.toml` 约束且已核验的 SDK wheel，以及经审核的目标 Linux 架构依赖。
下例在目标架构的 Linux Docker 主机上执行（POSIX shell）：

```bash
set -eu
mkdir -p dist
mkdir dist/container
cp ../wheels/vade_sdk-*.whl dist/container/
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/dist/container:/wheels" \
  python:3.12-slim python -m pip download --no-cache-dir --only-binary=:all: \
  -d /wheels 'setuptools>=68' wheel packaging 'websockets>=13' 'cryptography>=42'
docker build -t vade-memory:local .
docker run --rm --network=none vade-memory:local --check
```

**可选：用已核验的一对发行 wheel 构建。** 默认源码构建仍遵守 `pyproject.toml`，不能仅替换为不兼容的新版 SDK。
如已有配套发行制品，用全新的 `dist/container`，放入上述依赖 wheel，以及同批的一个 `vade_sdk-*.whl`
和一个 `memory_module-*.whl`。当前检出的 `manifest.json` 必须与发行模块一致。
从独立可信的核验记录取得两份小写 SHA-256，不要把待验证文件的自算值当作信任依据。
此模式直接安装这对 wheel，不修改源码版本或跳过依赖检查。摘要缺失/错误、依赖不匹配、清单不一致都会停止构建。

```bash
docker build --build-arg VADE_SDK_SHA256="${VADE_SDK_SHA256:?}" \
  --build-arg VADE_MODULE_SHA256="${VADE_MODULE_SHA256:?}" -t vade-memory:pair .
docker run --rm --network=none vade-memory:pair --check
```

下载步骤要访问软件源；镜像中的 pip **只使用本地 wheel**。镜像自带 SDK，入口直接接收模块参数。
联机时给每个实例挂独立持久卷 `/data`（uid 10001 可写，保留 `/data/module.key`），将匹配的 Linux
C-01 绑定目录只读挂到 `/opt/vade-protocol`。运行时传入 `CORE_PUBLIC_KEY` 和 `--core wss://…`，
不要在构建上下文放 Core 配置、实例私钥或凭据。裸进程与容器的真实调用一致性须另验。

同时持久化 `/data/memory.db` 和对应的 WAL/SHM 文件，不要把不同实例的数据卷混用。
`--self-test` 是离线自测，不会验证真实嵌入服务或演进订阅。

## 存储接口与 M4b

`store.MemoryBackend` 是唯一接口，`store.SqliteBackend` 是 v1 唯一实现。
`tools.py` 与 `evolve/` 都不接触 `sqlite3.Connection`；换真向量库或远程共享服务时
只换 backend，不改工具层。

M4a 已建好/提供（M4b 只调用，不改 `store.py`）：

- `staging_put / staging_list / staging_promote / staging_drop`
- `supersede` / `archive_row`
- `get_last_consolidate()` / `record_consolidate(kind, stats)`（`consolidate_run` 水位）
- `MemoryRecord` / `StagingRecord` / `ArchiveRecord` 的字段见 C-12

`evolve/` 包含规则、调度与归并逻辑。manifest 声明 `role="evolve"`、
`subscriptions=["session.turn","session.closed"]`、`injects=["session_id"]`。

### M4b 的模型连接（模块私有环境变量，不改 C-18）

四个模型触发器（`turn_review` / `session_close` / `consolidate` / `skill_evolve`）
需要一个真实模型。连接信息**不进** `[evolve]` 表——C-18 的 `[evolve]` 共 14 个键，
没有上游地址，往 `EvolveSettings` 加键会让 core 以「未知键」拒绝启动。这里照抄
embedder 的既有先例（`MEMORY_EMBEDDING_BASE_URL` 同样不在 `[memory]` schema 里）：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `MEMORY_EVOLVE_ENABLED` | `0` | 总开关；false ⇒ 不订阅、不写入、不调模型 |
| `MEMORY_EVOLVE_LLM_BASE_URL` | 空 | OpenAI 兼容地址，写到 `/v1` 这一级。空 ⇒ 纯规则 |
| `MEMORY_EVOLVE_LLM_API_KEY_ENV` | `MEMORY_API_KEY` | **变量名**，不是密钥本身；每次调用重读 |
| `MEMORY_EVOLVE_LLM_MODEL` | 空 | provider 的模型 id；空则退回 `evolve.model`（`"cheap"` 标签），**并打警告** |
| `MEMORY_EVOLVE_LLM_TIMEOUT_S` | `30` | 单次请求 socket 超时（0.1–120） |

只配 `MEMORY_EVOLVE_ENABLED=1` 而不配 `MEMORY_EVOLVE_LLM_BASE_URL` 时，模块正常启动、
打一行 `evolve enabled but MEMORY_EVOLVE_LLM_BASE_URL is unset` 警告，然后按纯规则跑。
超时/重试/降级语义全部在 `evolve/llm.py` 的 `EvolveLLM` 里，`evolve/openai_compat.py`
只负责「发一次非流式 POST，拿文本或抛错」。

### 可选：会话和演进预算限制（FR-9.66 候选）

普通记忆不需要转录授权。配套版本的可选[会话与演进费用上限](docs/SESSION-BUDGETS.md)
需 Core 与本模块分别启用，并核验当前授权实例、连接和完整配置。预算模式不接受缺项，
热更新只会收紧限制。这是单进程内的估算，不是跨实例、跨重启的累计账单上限；
账单硬上限请在提供方另设。它也不授予下文的结果核验权限。

### 可选：本机核验 lesson（AC-66 候选）

默认关闭。除演进本身需要的授权外，还须同时满足：

- Memory 本地显式设置 `MEMORY_EVOLVE_ENABLED=1` 和 `MEMORY_EVOLVE_RESULT_EVIDENCE=1`；
- Core 的 `[evolve]` 必须已启用并允许转录，白名单已授权该模块。Core **进程环境**中设置
  `VADE_TRANSCRIPT_RESULT_PEER`，值为 `com.example.memory#main@<公钥摘要>`（示意，请替换实际模块 ID、
  实例 ID 和摘要）。公钥摘要是对模块 X25519 公钥的原始 32 字节计算 SHA-256 得到的完整
  64 位小写十六进制，不是短指纹或 TLS 证书摘要。只接受单个实例，不用通配符或逗号列表；
  修改后重启 Core，这不是 `modules.*` 的布尔配置；
- 在线身份必须是相符的 `module_key`，清单声明 `role=evolve` 及 `transcript_result_digest_v1`
  布尔能力，已获 `session.turn` 和 `session.closed` 双主题授权，脱敏策略未剔除必要字段；
- Core、协议和 SDK 都支持相应证据扩展。原始 `v0.2.0-beta.1` SDK 不支持。
  只对声明风险和实际生效风险均为 low、且满足条件并成功完成的普通模块调用提供按调用区分的结果定位摘要，不补历史。未列入风险表的工具默认 high，即使人工批准执行也不产生此类证据；
  参数摘要、模型自述和任务状态都不是这种证据。

这是**停服务后，由受信操作者本地执行**的核验流程，不新增 HTTP、RPC 或模型工具。
在正确的数据目录、同一份授权配置和受保护的终端中先预览：

```bash
python -m memory_module.evolve verify-lesson --id "$LESSON_ID" --session-id "$ORIGINAL_SESSION_ID"
```

核对原始证据和提案：同一 Core、会话、工具、四段正文与主张，30 天内有两次独立观察，
轮次和结果定位摘要均不同（不代表结果内容必然不同）。预览不执行工具，也不自动认定主张成立。
人工确认后，才在同一命令追加 `--confirm` 和该次预览给出的确认值。普通 `memory/admin_promote` 不等于核验。
完整条件、拒绝行为与限制见 [本机核验说明](docs/LESSON-VERIFICATION.md)。

### 连接、授权与停机

演进需要含 `subscribe_events` 及对应生命周期钩子的 SDK，不能只看版本号。默认不订阅、不运行演进调度器。
对于不具备订阅能力的兼容旧 SDK，普通记忆工具仍可用；请求启用演进时记录警告并关闭相应工作与事件配置，
不退回到未获授权的事件处理器。
仅当模块显式启用演进时，每次注册后才向 Core 请求两项订阅，并携带额外脱敏项；
Core 的权限、白名单及脱敏仍是最终裁决。拒绝、部分授予或请求失败均不运行演进，
普通记忆工具保持可用。全部授权后才启动一次启动补跑检查及每日 UTC 03:00 整理；
断开时取消该连接的活动事件和调度任务，下次注册重新请求授权。
`module/config` 的 `evolve_enabled=false` 会撤销本地订阅、取消调度器与活动事件，
丢弃尚未整理的内存计数和回顾缓冲区，保留已保存的记忆及用量限制；普通记忆工具不受影响。
`true` 不能覆盖本地选择，且须重新获得 Core 授权。`nudge_interval` 接受 5–50 间的整数，
热更新已有回顾环形缓冲区长度，不重置计数器。用户纠正过的成功轨迹不生成技能。
合格的技能只向 Core 发送 `skill/proposal`，进入人工审核，不批准、不执行、不自动重发。
本地提案数量上限为 `MEMORY_EVOLVE_DAILY_BUDGET_SKILLS`（默认 5，范围 0–20，UTC 日）
和 `MEMORY_EVOLVE_SESSION_BUDGET_SKILLS`（默认 1，范围 0–3，每会话）。任一为 0
即不生成提案，不排队；这与日 token 预算的 0 表示不限不同。计数只保留在当前进程内。
`--health --health-port 0` 只运行本机清单探活，不打开数据库、不连接模型或 Core。

### 真实 Core 回环回归

在包含 Core、本地编译的 C-01 Python 绑定、配套 Python SDK 及本模块的开发环境运行
`python scripts/check_core_lifecycle.py`（上述源目录需在 `PYTHONPATH` 中）。
脚本使用临时目录和密钥，仅绑定 `127.0.0.1` 随机端口。真实注册并订阅后，
验证 Core 的 32 位十六进制会话 ID、上下文注入、私有读与跨会话隔离；三轮合成的
笔记记录以实际的 `session.turn` 和 `session.closed` 交付，模拟模型只生成待审核草稿。
最后验证热关闭后新事件不再送达；不调用真实模型，不安装技能。

## 已知限制

1. **私有 RPC 与会话隔离**：匹配的 SDK 通过 `ModuleApp.on_rpc` 接入上面的 7 个方法；
   它们不出现在模型工具列表中。会话标识来自 SDK 的 `current_call_context()`，
   不接受同名工具入参。缺少上下文时，写会话记忆会返回 `PERMISSION_DENIED`。
   客户端仍须通过 Core 的鉴权和管理面，不能直连这些私有方法。
2. **单实例设计**：`concurrency="exclusive"`，全量向量读进内存（20,000 条上限，
   1536 维约 120 MB 的 float32 `array`；有 numpy 时矩阵化加速）。多 core 共享不要
   直接复用，需要远程 backend。
3. **本地 hash embedding 是词法的，不是语义的**：生产应配
   `MEMORY_EMBEDDING_BASE_URL`；本地模式只保证离线可跑、确定性、可测。
4. **`OVERLOADED` 在 v1 很难触发**：淘汰总能腾出一个槽；只有归档失败/库不可写时
   才会返回。正常配额路径是“淘汰 + 写入”，不会静默丢新数据。
5. **hit_count 同步批量更新**：当前在一次 SQL `executemany` 内完成，不阻塞网络；
   没有做异步队列。语义正确，只是少了“后台合并”的延迟收益。
6. **没有 `admin_update`**：这是契约要求，不是遗漏；修改 = archive + remember。

## 安全边界

- 密钥只以**环境变量名**出现（`MEMORY_API_KEY_ENV`），代码/配置/仓库里没有字面量。
- 日志只允许 `text_digest` 与长度；`tools.py`、`store.py`、`embed.py` 均不打印正文。
- 错误信息最多 300 字，不回显正文、不回显 API key、不回显绝对路径之外的密钥材料。
- `forget` 是 high risk；`admin_*` 不做权限判断，但只有 core 能连（FR-5.7）。
