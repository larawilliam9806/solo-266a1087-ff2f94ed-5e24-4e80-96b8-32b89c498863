"""多分支推理引擎。

引擎把固定权重模型与分页 KV 缓存结合起来：

* 同一提示词一次 prefill，产生的物理帧在所有新分支间共享；
* 分支追加 token 时复用已有缓存做增量解码；
* 整次追加先做容量预检，物理页放不下则整次拒绝（CacheFullError），分支进度不变；
* 关闭分支仅回收引用计数归零的物理帧，可立即被其他分支的追加使用。

所有公开方法内部持有同一把锁，适配 Flask 多线程部署。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from .model import TinyCausalLM, TinyConfig
from .paged_cache import CacheFullError, PagedKVCache
from .swap_store import StoredPage, SwapIOError, SwapStore


class EngineError(ValueError):
    """请求参数类错误（对应 HTTP 400）。"""


class BranchNotFound(KeyError):
    """分支不存在（对应 HTTP 404）。"""


# 分支生命周期状态
STATE_ACTIVE = "active"      # 驻留内存，可追加续写
STATE_SWAPPED = "swapped"    # 已换出到文件，追加暂停，等待恢复


@dataclass
class Branch:
    branch_id: int
    prompt: list[int]
    tokens: list[int]
    page_table: list[int]
    length: int
    last_logits: np.ndarray  # 预测“下一 token”用的 logits
    created_from: int | None = None
    append_count: int = 0
    last_refused: str | None = None
    history: list[dict] = field(default_factory=list)
    status: str = STATE_ACTIVE
    # 换出后保留的元数据（恢复用），驻留时为初始值
    swap_path: str | None = None
    swap_page_count: int = 0
    swap_reclaimed_pages: int = 0
    # 换出后仍驻留、可直接共享的逻辑页下标 -> (物理帧 id, 校验和)
    swap_resident: dict = field(default_factory=dict)


class InferenceEngine:
    def __init__(self, config: TinyConfig | None = None,
                 page_size: int = 4, max_pages: int = 16,
                 swap_dir: str | None = None):
        self.cfg = config or TinyConfig()
        self.model = TinyCausalLM(self.cfg)
        self.cache = PagedKVCache(
            n_layers=self.cfg.n_layers,
            n_heads=self.cfg.n_heads,
            head_dim=self.cfg.head_dim,
            page_size=page_size,
            max_pages=max_pages,
        )
        self.swap = SwapStore(
            swap_dir or "data/swap",
            n_layers=self.cfg.n_layers,
            n_heads=self.cfg.n_heads,
            head_dim=self.cfg.head_dim,
        )
        self._lock = threading.RLock()
        self._branches: dict[int, Branch] = {}
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def _validate_ids(self, ids, name: str) -> list[int]:
        if not isinstance(ids, (list, tuple)):
            raise EngineError(f"{name} 必须是 token ID 列表")
        out: list[int] = []
        for tid in ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise EngineError(f"{name} 中的 token ID 必须是整数，收到 {tid!r}")
            if not (0 <= tid < self.cfg.vocab_size):
                raise EngineError(
                    f"{name} 中的 token ID {tid} 超出词表范围 [0, {self.cfg.vocab_size - 1}]")
            out.append(tid)
        return out

    @staticmethod
    def _top5(logits: np.ndarray) -> list[dict]:
        order = np.argsort(logits)[::-1][:5]
        return [{"token_id": int(i), "logit": float(logits[i])} for i in order]

    def _branch_view(self, b: Branch) -> dict:
        view = {
            "branch_id": b.branch_id,
            "prompt": list(b.prompt),
            "tokens": list(b.tokens),
            "length": b.length,
            "status": b.status,
            "logical_pages": len(b.page_table),
            "page_table": list(b.page_table),
            "append_count": b.append_count,
            "last_refused": b.last_refused,
            "prediction": {
                "next_token_id": int(np.argmax(b.last_logits)),
                "top5": self._top5(b.last_logits),
            },
            "history": list(b.history),
        }
        if b.status == STATE_SWAPPED:
            view["swap"] = {
                "swapped": True,
                "path": b.swap_path,
                "page_count": b.swap_page_count,
                "reclaimed_pages": b.swap_reclaimed_pages,
                "resident_pages": len(b.swap_resident),
            }
        else:
            view["swap"] = {"swapped": False}
        return view

    # ------------------------------------------------------------------ #
    # 创建分支：同一提示词只 prefill 一次，物理帧跨分支共享
    # ------------------------------------------------------------------ #
    def create_branches(self, prompt_ids, count: int = 1) -> list[dict]:
        ids = self._validate_ids(prompt_ids, "prompt")
        if not ids:
            raise EngineError("提示词不能为空")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise EngineError("分支数量必须是正整数")
        if len(ids) >= self.cfg.max_pos:
            raise EngineError(f"提示词长度达到 max_pos={self.cfg.max_pos}，无法续写")

        with self._lock:
            need = math.ceil(len(ids) / self.cache.page_size)
            if need > self.cache.free_pages:
                raise CacheFullError(need, self.cache.free_pages)

            logits, kv = self.model.prefill(ids)
            base_table = self.cache.allocate_prefill(kv)

            created: list[dict] = []
            for i in range(count):
                bid = self._next_id
                self._next_id += 1
                table = base_table if i == 0 else self.cache.fork(base_table)
                b = Branch(
                    branch_id=bid,
                    prompt=list(ids),
                    tokens=list(ids),
                    page_table=table,
                    length=len(ids),
                    last_logits=logits[-1].copy(),
                )
                self._branches[bid] = b
                created.append(self._branch_view(b))
            return created

    # ------------------------------------------------------------------ #
    # 追加续写：复用缓存做增量解码，整次容量预检，失败则进度不变
    # ------------------------------------------------------------------ #
    def append_tokens(self, branch_id: int, new_ids) -> dict:
        ids = self._validate_ids(new_ids, "tokens")
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.status == STATE_SWAPPED:
                raise EngineError(
                    f"分支 {branch_id} 已换出到文件，恢复前暂停追加；"
                    "请先调用恢复接口再续写")
            if not ids:
                b.last_refused = None
                return self._branch_view(b)
            if b.length + len(ids) > self.cfg.max_pos:
                raise EngineError(
                    f"追加后长度 {b.length + len(ids)} 超过 max_pos={self.cfg.max_pos}")

            # 容量预检：不够则整次拒绝，不改动任何状态
            if not self.cache.can_append(b.page_table, len(ids)):
                need, _ = self.cache._append_requirements(b.page_table, len(ids))
                b.last_refused = (
                    f"页数不足：本次追加需要 {need} 个空闲页，"
                    f"当前仅剩 {self.cache.free_pages} 个")
                raise CacheFullError(need, self.cache.free_pages)

            # 逐 token 增量解码，先收集结果，全部成功后再写入分页缓存
            staged: list[tuple[int, np.ndarray, list]] = []
            past_kv = self.cache.gather(b.page_table)
            for tid in ids:
                position = b.length + len(staged)
                logits, new_kv = self.model.decode_step(tid, position, past_kv)
                # 把本 token 的 KV 拼到工作副本上，供后续 token 注意力使用
                past_kv = [
                    (np.concatenate([k, nk[None]], axis=0),
                     np.concatenate([v, nv[None]], axis=0))
                    for (k, v), (nk, nv) in zip(past_kv, new_kv)
                ]
                staged.append((tid, logits, new_kv))

            kv_arrays = [
                (np.stack([s[2][layer][0] for s in staged], axis=0),
                 np.stack([s[2][layer][1] for s in staged], axis=0))
                for layer in range(self.cfg.n_layers)
            ]
            self.cache.append(b.page_table, kv_arrays)

            b.tokens.extend(ids)
            b.length += len(ids)
            b.append_count += 1
            b.last_logits = staged[-1][1].copy()
            b.last_refused = None
            b.history.append({
                "seq": b.append_count,
                "appended": list(ids),
                "next_token_id": int(np.argmax(b.last_logits)),
            })
            return self._branch_view(b)

    # ------------------------------------------------------------------ #
    # 换出/恢复：把不续写的分支写入本地文件，腾出独占物理页
    # ------------------------------------------------------------------ #
    def swap_out_branch(self, branch_id: int) -> dict:
        """把分支的全部逻辑页 KV 换出到本地文件。

        * 先完成整份文件写入（原子 rename），成功后才动页池；
          写盘失败抛 :class:`SwapIOError`，分支原样留在内存；
        * 只释放该分支原先独占的帧（引用计数归零者），
          与其他分支共享的帧保持驻留，恢复时继续共用；
        * 换出后序列、预测与历史完整保留，追加暂停直到恢复。
        """
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.status == STATE_SWAPPED:
                raise EngineError(f"分支 {branch_id} 已处于换出状态")
            if not b.page_table:
                raise EngineError(f"分支 {branch_id} 没有可换出的缓存页")

            # 1) 逐页导出内容与校验和（此时不修改任何缓存状态）
            pages: list[StoredPage] = []
            for idx, fid in enumerate(b.page_table):
                fill = int(self.cache.fill[fid])
                k_bytes, v_bytes = self.cache.frame_bytes(fid)
                k = np.frombuffer(k_bytes, dtype="<f4").reshape(
                    self.cfg.n_layers, fill, self.cfg.n_heads,
                    self.cfg.head_dim).copy()
                v = np.frombuffer(v_bytes, dtype="<f4").reshape(
                    self.cfg.n_layers, fill, self.cfg.n_heads,
                    self.cfg.head_dim).copy()
                pages.append(StoredPage(
                    frame_id=fid, fill=fill,
                    checksum=self.cache.frame_checksum(fid), k=k, v=v))

            # 2) 整份写盘：失败直接抛出，页池与分支均不改动
            path = self.swap.write(branch_id, self.cache.page_size, pages)

            # 3) 释放引用：仅独占帧真正回到空闲池
            reclaimed = self.cache.release_exclusive(b.page_table)

            # 4) 释放后仍驻留的才是共享页（独占帧引用已归零并回收），
            #    记录逻辑页下标 -> (物理帧 id, 校验和)，恢复时优先继续共用
            resident: dict[int, tuple[int, str]] = {}
            for idx, fid in enumerate(b.page_table):
                if self.cache.is_frame_resident(fid):
                    resident[idx] = (fid, pages[idx].checksum)

            old_table = list(b.page_table)
            b.page_table = []
            b.status = STATE_SWAPPED
            b.swap_path = path
            b.swap_page_count = len(pages)
            b.swap_reclaimed_pages = reclaimed
            b.swap_resident = resident
            view = self._branch_view(b)
            view["former_page_table"] = old_table
            return view

    def swap_in_branch(self, branch_id: int) -> dict:
        """从换出文件恢复分支，无需重算前缀即可继续续写。

        * 先读完全部文件页（含校验和），读盘失败抛 :class:`SwapIOError`，
          分支保持换出、页池原样，可重试；
        * 原物理帧仍驻留且内容未变（校验和一致）的页继续共享，
          其余页需要新分配空闲帧并从文件补齐；
        * 空闲帧不足时抛 :class:`CacheFullError`，分支保持换出、页池不变；
        * 全部成功后删除换出文件，分支恢复为可追加状态。
        """
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.status != STATE_SWAPPED:
                raise EngineError(f"分支 {branch_id} 未处于换出状态，无需恢复")

            # 1) 完整读盘 + 校验：任何 IO/格式问题都在改动页池之前抛出
            page_size, pages = self.swap.read(branch_id)
            if page_size != self.cache.page_size:
                raise SwapIOError(
                    f"分支 {branch_id} 换出文件页大小 {page_size} "
                    f"与当前 {self.cache.page_size} 不一致，拒绝恢复")
            if len(pages) != b.swap_page_count:
                raise SwapIOError(
                    f"分支 {branch_id} 换出文件页数 {len(pages)} "
                    f"与元数据 {b.swap_page_count} 不一致")

            # 2) 决定每页的去向：驻留原帧直接共享，其余分配新帧
            plan: list[tuple[int, StoredPage]] = []
            need = 0
            for idx, page in enumerate(pages):
                resident = b.swap_resident.get(idx)
                if (resident is not None
                        and resident[0] == page.frame_id
                        and self.cache.is_frame_resident(page.frame_id)
                        and self.cache.frame_checksum(page.frame_id)
                        == page.checksum):
                    plan.append((page.frame_id, page))  # 复用驻留帧
                else:
                    plan.append((-1, page))             # 待分配
                    need += 1

            if need > self.cache.free_pages:
                # 页池不动，分支保持换出，前端可引导腾页后重试
                raise CacheFullError(need, self.cache.free_pages)

            # 3) 分配新帧并从文件补齐；复用帧重新挂上引用
            new_table: list[int] = []
            reused = 0
            for fid, page in plan:
                if fid == -1:
                    fid = self.cache._alloc_frame()
                    k_flat = np.ascontiguousarray(page.k, dtype="<f4").tobytes()
                    v_flat = np.ascontiguousarray(page.v, dtype="<f4").tobytes()
                    self.cache.import_frame(fid, page.fill, k_flat, v_flat)
                else:
                    self.cache.refs[fid] += 1
                    reused += 1
                new_table.append(fid)

            # 4) 恢复分支状态并清理换出文件（清理失败不影响内存中的恢复结果）
            b.page_table = new_table
            b.status = STATE_ACTIVE
            b.swap_path = None
            b.swap_resident = {}
            b.swap_page_count = 0
            b.swap_reclaimed_pages = 0
            try:
                self.swap.delete(branch_id)
            except SwapIOError:
                pass
            view = self._branch_view(b)
            view["swap_in"] = {
                "reused_resident_pages": reused,
                "restored_from_file_pages": len(pages) - reused,
            }
            return view

    # ------------------------------------------------------------------ #
    # 关闭/重置：只回收无人再用的页，并清理换出文件
    # ------------------------------------------------------------------ #
    def close_branch(self, branch_id: int) -> dict:
        with self._lock:
            b = self._branches.pop(branch_id, None)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if b.status == STATE_SWAPPED:
                # 换出时该分支对所有帧的引用都已释放（独占帧回收、共享帧减引用），
                # 这里只需删除换出文件；驻留帧归其他分支继续持有
                try:
                    self.swap.delete(branch_id)
                    removed = True
                except SwapIOError:
                    removed = False
                return {
                    "closed_branch": branch_id,
                    "reclaimed_pages": 0,
                    "used_pages": self.cache.used_pages,
                    "swap_file_removed": removed,
                }
            before = self.cache.used_pages
            self.cache.release(b.page_table)
            return {
                "closed_branch": branch_id,
                "reclaimed_pages": before - self.cache.used_pages,
                "used_pages": self.cache.used_pages,
            }

    def reset(self) -> dict:
        with self._lock:
            n = len(self._branches)
            removed_swap = 0
            for bid, b in self._branches.items():
                if b.status == STATE_SWAPPED:
                    # 帧引用在换出时已释放，仅清理换出文件
                    try:
                        if self.swap.delete(bid):
                            removed_swap += 1
                    except SwapIOError:
                        pass
                else:
                    self.cache.release(b.page_table)
            self._branches.clear()
            self._next_id = 1
            return {
                "closed_branches": n,
                "removed_swap_files": removed_swap,
                "used_pages": self.cache.used_pages,
            }

    # ------------------------------------------------------------------ #
    # 等价性校验：增量结果必须与从头推理一致
    # ------------------------------------------------------------------ #
    def verify_branch(self, branch_id: int, atol: float = 1e-5) -> dict:
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            full = self.model.forward_full(b.tokens)
            ref = full[-1]
            max_diff = float(np.max(np.abs(ref - b.last_logits)))
            return {
                "branch_id": branch_id,
                "length": b.length,
                "max_abs_diff": max_diff,
                "atol": atol,
                "consistent": bool(max_diff <= atol),
                "full_next_token_id": int(np.argmax(ref)),
                "incremental_next_token_id": int(np.argmax(b.last_logits)),
            }

    # ------------------------------------------------------------------ #
    # 总览快照
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "config": {
                    "vocab_size": self.cfg.vocab_size,
                    "dim": self.cfg.dim,
                    "n_layers": self.cfg.n_layers,
                    "n_heads": self.cfg.n_heads,
                    "head_dim": self.cfg.head_dim,
                    "max_pos": self.cfg.max_pos,
                    "seed": self.cfg.seed,
                    "page_size": self.cache.page_size,
                    "max_pages": self.cache.max_pages,
                },
                "cache": {
                    "max_pages": self.cache.max_pages,
                    "used_pages": self.cache.used_pages,
                    "free_pages": self.cache.free_pages,
                    "page_size": self.cache.page_size,
                    "frames": self.cache.frame_snapshot(),
                },
                "branches": [self._branch_view(b)
                             for b in sorted(self._branches.values(),
                                             key=lambda x: x.branch_id)],
            }
