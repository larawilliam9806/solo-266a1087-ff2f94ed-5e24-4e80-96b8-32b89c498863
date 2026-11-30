# 微型因果模型 · 分页 KV 缓存多分支推理演示

用 **Flask + NumPy** 实现的本地推理页：内置一个固定权重的微型因果注意力模型，
在同一提示词上一次创建多个续写分支，通过**定长页（paged）KV 缓存**在分支间共享前缀，
并实时展示每个分支的序列、下一 token 预测与**实际占用的物理缓存总页数**。

暂时不续写的分支可以**换出（swap out）到本地文件**腾出物理页，需要时再
**恢复（swap in）**：驻留且未改动的原页继续共享，其余页从文件补齐，
无需重算前缀即可接着续写。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| Flask + NumPy 本地推理页，内置固定权重微型因果注意力模型 | `app/model.py`（2 层 Pre-LN 多头因果 Transformer，权重由固定种子生成且不更新）、`app/web.py` |
| docker compose 启动 | `docker-compose.yml` + `Dockerfile`（换出目录挂载命名卷 `kv_swap`） |
| 输入提示词 token ID，一次创建多个分支 | `POST /api/branches`，页面对应“创建分支”表单 |
| 每支可追加一串 token | `POST /api/branches/<id>/append` |
| 查看各支序列、下一 token 预测、实际缓存总页数 | 页面分支卡片 + 物理帧面板；`GET /api/state` |
| KV 缓存定长页，分支共用初始前缀 | `app/paged_cache.py`：页表 + 物理帧引用计数，fork 只复制页表 |
| 未填满的末页也只存一份 | 末帧同样带引用计数共享，直到某分支写入才写时复制（COW） |
| 追加时复用已有缓存，且与从头推理一致 | 引擎增量解码；`POST /api/branches/<id>/verify` 与 `model.forward_full` 对比（测试保证误差 ≤ 1e-5） |
| 页数上限可配 | 环境变量 `CACHE_MAX_PAGES` / `CACHE_PAGE_SIZE` |
| 放不下整次追加则提示页数不足，分支进度照旧 | 追加前整次容量预检（含 COW 帧），不足返回 HTTP 409，任何状态不修改 |
| 关闭分支只回收无人再用的页 | 引用计数归零才回收到空闲池，立即可被其他分支追加复用 |
| 暂不续写的分支可从网页换出到本地文件，腾出 KV 页 | `POST /api/branches/<id>/swap-out`，文件落在 `SWAP_DIR`（`app/swap_store.py`，临时文件 + 原子 rename） |
| 换出只腾出该分支原先独占的物理页 | 逐帧释放引用，引用计数归零的独占帧才回池；共享帧减引用后仍驻留 |
| 写盘失败继续留在内存 | 先整份写盘成功才动页池；失败抛 `SwapIOError`（HTTP 500），页表与页池原样，可重试 |
| 换出卡片保留序列和预测，恢复前暂停追加 | 换出后 `tokens` / `prediction` / 历史照常返回，追加接口返回 400，前端禁用续写输入 |
| 恢复时共用仍驻留且未改动的原页，其余从文件补齐 | 每页带 SHA-256 校验和：原帧仍驻留且校验和一致则重新挂引用共享，否则分配空闲帧从文件导入 |
| 恢复无需重算前缀即可接着续写 | 恢复后 `verify` 仍与从头推理一致，可直接继续 `append` |
| 文件读失败或空闲页不足时分支保持换出、页池照旧、可重试 | 先完整读盘+校验再动页池；页不足返回 409 且不分配任何帧，重试接口即可 |
| 关闭分支或重置时清理对应文件 | `DELETE /api/branches/<id>` 与 `POST /api/reset` 都会删除换出文件 |

## 目录结构

```
app/
  model.py        # 固定权重微型因果 LM（prefill / decode_step / forward_full）
  paged_cache.py  # 定长页 KV 缓存：帧池、页表、引用计数、COW、帧导入导出
  swap_store.py   # 换出文件格式：逐页 K/V 落盘、SHA-256 校验、原子写与损坏检测
  engine.py       # 多分支推理引擎、容量预检、换出/恢复、等价性校验、线程锁
  config.py       # 环境变量配置
  web.py          # Flask 路由与错误映射
  wsgi.py         # gunicorn / 开发服务器入口
  templates/ static/  # 单页前端（原生 JS）
tests/            # pytest：模型等价性、分页缓存、换出存储、引擎、API、需求端到端
Dockerfile, docker-compose.yml, requirements.txt
```

## 启动方式

### docker compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

### 本地直接运行

```bash
python3 -m virtualenv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app.wsgi:app
# 或开发模式：.venv/bin/python -m app.wsgi
```

> gunicorn 必须保持单 worker（多线程即可）：分页缓存是进程内状态，
> 多 worker 会各自持有独立缓存。

## 可配置环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CACHE_PAGE_SIZE` | 4 | 每个物理页可容纳的 token KV 槽位数 |
| `CACHE_MAX_PAGES` | 16 | 物理页总数上限（超出即触发页数不足） |
| `SWAP_DIR` | `data/swap` | 分支换出文件目录；compose 中为 `/data/swap` 并挂载命名卷持久化 |
| `MODEL_VOCAB_SIZE` | 64 | 词表大小，合法 token ID 范围 `[0, vocab-1]` |
| `MODEL_DIM` / `MODEL_N_LAYERS` / `MODEL_N_HEADS` / `MODEL_MLP_HIDDEN` | 32/2/2/64 | 模型结构 |
| `MODEL_MAX_POS` | 128 | 最大序列长度 |
| `MODEL_SEED` | 1234 | 固定权重随机种子（同种子权重逐位一致） |

## HTTP API 摘要

```bash
# 一次创建 3 个共享前缀的分支
curl -X POST localhost:8000/api/branches \
  -H 'Content-Type: application/json' \
  -d '{"prompt_ids": [1,2,3,4,5], "count": 3}'

# 向分支 1 追加一串 token
curl -X POST localhost:8000/api/branches/1/append \
  -H 'Content-Type: application/json' -d '{"token_ids": [6,7,8]}'

# 校验增量缓存推理与从头推理是否一致
curl -X POST localhost:8000/api/branches/1/verify

# 换出到本地文件（只腾出独占物理页，共享页驻留；返回换出元数据）
curl -X POST localhost:8000/api/branches/1/swap-out

# 从文件恢复（驻留且未改动的原页继续共享，其余页读盘补齐）
curl -X POST localhost:8000/api/branches/1/swap-in

# 关闭分支（仅回收引用计数归零的页；换出分支同时删除换出文件）
curl -X DELETE localhost:8000/api/branches/1

# 全量状态：模型配置、物理帧占用（含引用数/填充度）、各分支页表与预测
curl localhost:8000/api/state
```

错误约定：参数非法返回 `400`；分支不存在返回 `404`；
缓存页数不足以容纳**整次**追加或恢复时返回 `409`，响应体包含
`required`（本次需要的空闲页数）与 `available`（当前空闲页数），分支进度/换出状态保持不变；
换出文件读写或校验失败返回 `500`（`error=swap_io_error`）：换出失败时分支原样驻留内存，
恢复失败时分支保持换出、页池不变，修复磁盘/文件后重试同一接口即可。

## 换出与恢复语义

- 换出文件为自描述二进制格式（魔数 + JSON 头 + 逐页 K/V 原始字节，不依赖 pickle），
  每页记录原物理帧 id、`fill` 与内容 SHA-256；写入走“临时文件 + `os.replace`”原子提交。
- 换出顺序：先导出全部页并完成整份写盘，**成功后**才逐帧释放引用——
  写盘失败不会触碰页池，分支继续留在内存可正常续写。
- 释放后引用计数归零的独占帧回到空闲池（即“腾出这条分支原先独占的物理页”）；
  仍被其他分支持有的共享帧保持驻留，其逻辑页下标、帧 id 与校验和记在分支元数据中。
- 换出期间分支卡片照常展示完整序列、下一 token 预测与追加历史，
  但续写入口禁用，`append` 接口返回 `400`。
- 恢复时先读完全部文件页并逐页校验（任何 IO/损坏错误都在分配帧之前抛出），
  再对每页判断：原帧仍驻留且校验和一致 → 直接重新挂引用共享；
  否则从空闲池分配新帧并导入文件内容。所需空闲帧数先整体预检，
  不足则整次拒绝（409），不产生半恢复状态。
- 恢复完成后页内容与换出前逐位一致，`verify` 仍通过，无需重算前缀即可继续追加；
  换出文件随即删除。关闭换出分支或全局重置也会清理对应文件。

## 分页缓存语义

- 物理内存预分配为 `max_pages` 个定长帧，每帧按层保存 K/V：
  形状 `(max_pages, n_layers, page_size, n_heads, head_dim)`。
- 每个分支持有页表（逻辑页 → 物理帧 id）。同提示词只 prefill 一次，
  其余分支 `fork` 页表，物理帧引用计数加一，**包括未填满的末页**。
- 向共享的**未满末帧**追加时触发 COW：复制出私有帧再写入，其他分支不受影响；
  已填满的帧不可变，追加只会分配新帧，无需复制。
- 整次追加先做容量预检（COW 帧 + 新帧数一起算），放不下则整次拒绝，
  不会出现写一半的中间状态。
- 关闭分支时逐帧递减引用计数，只有归零的帧回到空闲池；
  空闲池中的帧会被后续追加重新分配。

## 测试

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

关键断言：

1. 逐位置增量解码 logits 与完整序列从头推理一致（`atol=1e-5`）；
2. 4 个分支共享 6-token 前缀时物理上只占 `ceil(6/4)=2` 帧，末页仅一份；
3. COW 后两支末帧分离、首帧仍共享，且双方都与从头推理一致；
4. 页数不足时抛 `CacheFullError`（API 409），页表、填充度、序列长度均不变；
5. 关闭分支只回收无引用帧，回收后的帧可立即被其他分支追加复用；
6. 换出只腾独占帧、共享帧驻留；恢复后 KV 与换出前逐位相等、`verify` 通过且可直接续写；
7. 写盘失败分支原样驻留；读盘失败/文件损坏/空闲页不足时分支保持换出、页池不变且可重试；
8. 帧被回收并写入新内容后，校验和失配，恢复会改从文件重建，不会错误共享；
9. 关闭换出分支与全局重置都会清理换出文件。
