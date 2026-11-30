"""引擎层换出/恢复语义。

覆盖需求：
* 换出只腾出分支原先独占的物理页，共享页保持驻留；
* 换出后保留序列与预测，恢复前追加被拒；
* 写盘失败分支原样留在内存；
* 恢复时继续共用仍驻留且未改动的原页，其余从文件补齐，无需重算前缀；
* 文件读失败或空闲页不足时分支保持换出、页池照旧，可重试；
* 关闭分支/重置时清理换出文件。
"""

import os

import numpy as np
import pytest

from app.engine import STATE_ACTIVE, STATE_SWAPPED, InferenceEngine
from app.paged_cache import CacheFullError
from app.swap_store import SwapIOError

PROMPT = [1, 2, 3, 4, 5]


def _kv_of(engine, branch_id):
    """取分支当前 gather 后的首位置 K，用于恢复后逐位比对。"""
    b = engine._branches[branch_id]
    return engine.cache.gather(b.page_table)


def test_swap_out_reclaims_only_exclusive_frames_and_keeps_shared(engine):
    engine.create_branches(PROMPT, count=2)   # 2 帧，全部共享，refs=2
    engine.append_tokens(1, [9, 9, 9, 9])     # COW 出分支 1 的私有帧
    state = engine.snapshot()
    used_before = state["cache"]["used_pages"]
    t1_before = next(b for b in state["branches"] if b["branch_id"] == 1)
    table_before = list(t1_before["page_table"])

    view = engine.swap_out_branch(1)
    assert view["status"] == STATE_SWAPPED
    assert view["logical_pages"] == 0 and view["page_table"] == []
    # 序列与预测保留
    assert view["tokens"] == PROMPT + [9, 9, 9, 9]
    assert "prediction" in view and view["prediction"]["next_token_id"] >= 0

    state = engine.snapshot()
    # 共享前缀首帧仍驻留（被分支 2 引用），只有分支 1 独占的帧被腾出
    assert state["cache"]["used_pages"] < used_before
    reclaimed = view["swap"]["reclaimed_pages"]
    assert reclaimed >= 1
    assert used_before - state["cache"]["used_pages"] == reclaimed
    # 记录的驻留页指向仍在池中的原帧
    for idx, (fid, _) in engine._branches[1].swap_resident.items():
        assert engine.cache.is_frame_resident(fid)
        assert table_before[idx] == fid
    # 换出文件存在
    assert os.path.exists(engine.swap.path_for(1))


def test_swap_out_pauses_append_until_restore(engine):
    engine.create_branches(PROMPT, count=1)
    engine.swap_out_branch(1)
    from app.engine import EngineError
    with pytest.raises(EngineError):
        engine.append_tokens(1, [6])
    # 重复换出也拒绝
    with pytest.raises(EngineError):
        engine.swap_out_branch(1)


def test_restore_reuses_resident_pages_and_reloads_others_without_recompute(engine):
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [9, 9, 9, 9])
    kv_before = _kv_of(engine, 1)
    logits_before = engine._branches[1].last_logits.copy()
    table_before = list(engine._branches[1].page_table)

    view_out = engine.swap_out_branch(1)
    resident_fids = {idx: fid for idx, (fid, _) in
                     engine._branches[1].swap_resident.items()}

    view = engine.swap_in_branch(1)
    assert view["status"] == STATE_ACTIVE
    info = view["swap_in"]
    # 驻留共享页被直接复用
    assert info["reused_resident_pages"] == len(resident_fids)
    assert info["restored_from_file_pages"] >= 1
    table_after = view["page_table"]
    for idx, fid in resident_fids.items():
        assert table_after[idx] == fid  # 原帧继续共用，未重新分配
    # 页内容与换出前逐位一致 -> 无需重算前缀
    kv_after = _kv_of(engine, 1)
    for (k0, v0), (k1, v1) in zip(kv_before, kv_after):
        np.testing.assert_array_equal(k0, k1)
        np.testing.assert_array_equal(v0, v1)
    np.testing.assert_array_equal(logits_before,
                                  engine._branches[1].last_logits)

    # 恢复后可立即续写，且与从头推理一致
    resumed = engine.append_tokens(1, [10, 11])
    assert resumed["tokens"][-2:] == [10, 11]
    assert engine.verify_branch(1)["consistent"] is True
    # 换出文件已清理
    assert not os.path.exists(engine.swap.path_for(1))
    assert table_before is not table_after


def test_restore_after_shared_frame_recycled_rebuilds_from_file(engine):
    """原帧被回收并复用后，校验和不再匹配，恢复必须从文件补出新帧。"""
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [9, 9])
    engine.swap_out_branch(1)
    # 关掉分支 2，共享前缀帧全部回到空闲池；再用别的分支占用并改写它们
    engine.close_branch(2)
    engine.create_branches([7, 7, 7, 7, 7, 7, 7, 7], count=1)  # 重新分配旧帧

    view = engine.swap_in_branch(1)
    # 没有任何驻留页可复用，全部从文件补齐
    assert view["swap_in"]["reused_resident_pages"] == 0
    assert view["swap_in"]["restored_from_file_pages"] == view["logical_pages"]
    assert engine.verify_branch(1)["consistent"] is True
    engine.append_tokens(1, [12])
    assert engine.verify_branch(1)["consistent"] is True


def test_swap_write_failure_keeps_branch_resident(engine, monkeypatch):
    engine.create_branches(PROMPT, count=1)
    table_before = list(engine._branches[1].page_table)
    used_before = engine.snapshot()["cache"]["used_pages"]

    def boom(*args, **kwargs):
        raise SwapIOError("模拟磁盘故障")

    monkeypatch.setattr(engine.swap, "write", boom)
    with pytest.raises(SwapIOError):
        engine.swap_out_branch(1)

    b = engine._branches[1]
    assert b.status == STATE_ACTIVE
    assert b.page_table == table_before          # 页表原样
    assert engine.snapshot()["cache"]["used_pages"] == used_before
    # 分支仍可正常追加
    view = engine.append_tokens(1, [6])
    assert view["tokens"][-1] == 6
    assert engine.verify_branch(1)["consistent"] is True


def test_restore_read_failure_keeps_branch_swapped_and_pool_intact(engine, monkeypatch):
    engine.create_branches(PROMPT, count=1)
    engine.append_tokens(1, [9, 9])
    engine.swap_out_branch(1)
    used_before = engine.snapshot()["cache"]["used_pages"]

    def boom(*args, **kwargs):
        raise SwapIOError("模拟读盘失败")

    monkeypatch.setattr(engine.swap, "read", boom)
    with pytest.raises(SwapIOError):
        engine.swap_in_branch(1)

    b = engine._branches[1]
    assert b.status == STATE_SWAPPED             # 保持换出
    assert b.page_table == []
    assert engine.snapshot()["cache"]["used_pages"] == used_before

    # 解除故障后可重试成功
    monkeypatch.undo()
    view = engine.swap_in_branch(1)
    assert view["status"] == STATE_ACTIVE
    assert engine.verify_branch(1)["consistent"] is True


def test_restore_with_corrupted_file_keeps_branch_swapped(engine):
    engine.create_branches(PROMPT, count=1)
    engine.swap_out_branch(1)
    path = engine.swap.path_for(1)
    raw = bytearray(open(path, "rb").read())
    raw[-1] ^= 0xFF
    with open(path, "wb") as fh:
        fh.write(raw)

    used_before = engine.snapshot()["cache"]["used_pages"]
    with pytest.raises(SwapIOError):
        engine.swap_in_branch(1)
    assert engine._branches[1].status == STATE_SWAPPED
    assert engine.snapshot()["cache"]["used_pages"] == used_before


def test_restore_insufficient_free_pages_is_retryable(model_cfg, tmp_path):
    # 小页池：换出后用其他分支把池占满，恢复时空闲页不足
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=4,
                          swap_dir=str(tmp_path / "swap"))
    eng.create_branches(PROMPT, count=1)          # 2 帧
    eng.append_tokens(1, [9, 9, 9, 9])            # 共 3 帧
    eng.swap_out_branch(1)                        # 腾出 3 帧（无共享者）
    assert eng.snapshot()["cache"]["used_pages"] == 0

    eng.create_branches([1] * 12, count=1)        # 占满 3+1=4 帧
    used_before = eng.snapshot()["cache"]["used_pages"]
    with pytest.raises(CacheFullError) as ei:
        eng.swap_in_branch(1)
    assert ei.value.required > ei.value.available

    b = eng._branches[1]
    assert b.status == STATE_SWAPPED             # 保持换出，页池照旧
    assert eng.snapshot()["cache"]["used_pages"] == used_before

    # 腾出空间后重试恢复成功
    eng.close_branch(2)
    view = eng.swap_in_branch(1)
    assert view["status"] == STATE_ACTIVE
    assert eng.verify_branch(1)["consistent"] is True


def test_close_swapped_branch_removes_file_and_shared_refs(engine):
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [9])
    engine.swap_out_branch(1)
    path = engine.swap.path_for(1)
    assert os.path.exists(path)

    result = engine.close_branch(1)
    assert not os.path.exists(path)
    assert result["swap_file_removed"] is True
    # 分支 2 的共享帧仍在
    assert all(engine.cache.is_frame_resident(fid)
               for fid in engine._branches[2].page_table)
    from app.engine import BranchNotFound
    with pytest.raises(BranchNotFound):
        engine.swap_in_branch(1)


def test_reset_cleans_swap_files(engine):
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [9])
    engine.swap_out_branch(1)
    path = engine.swap.path_for(1)
    assert os.path.exists(path)

    result = engine.reset()
    assert result["closed_branches"] == 2
    assert result["removed_swap_files"] == 1
    assert not os.path.exists(path)
    assert engine.snapshot()["cache"]["used_pages"] == 0


def test_swap_round_trip_under_shared_prefix_with_sibling_appends(engine):
    """兄弟分支在换出期间继续追加并改动缓存，恢复后的分支内容仍正确。"""
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [20, 21])
    engine.swap_out_branch(1)

    # 分支 2 持续追加，触发 COW、分配新帧
    engine.append_tokens(2, [30, 31, 30, 31, 30])
    assert engine.verify_branch(2)["consistent"] is True

    view = engine.swap_in_branch(1)
    assert view["tokens"] == PROMPT + [20, 21]
    assert engine.verify_branch(1)["consistent"] is True
    engine.append_tokens(1, [22])
    assert engine.verify_branch(1)["consistent"] is True


def test_swap_out_writes_full_physical_frame_contents(engine):
    engine.create_branches(PROMPT, count=1)
    kv_before = _kv_of(engine, 1)
    engine.swap_out_branch(1)
    _, pages = engine.swap.read(1)
    total_slots = sum(p.fill for p in pages)
    assert total_slots == len(PROMPT)
    # 文件中的首帧首位置 K 与缓存导出一致
    k0_file = pages[0].k[0, 0, 0, 0]
    assert k0_file == kv_before[0][0][0, 0, 0]


def test_swap_out_when_all_frames_shared_reclaims_nothing_but_still_offloads(engine):
    engine.create_branches(PROMPT, count=3)  # 2 帧，refs=3，全部共享
    used_before = engine.snapshot()["cache"]["used_pages"]
    view = engine.swap_out_branch(1)
    # 没有独占帧，物理页一个都腾不出来，但分支页表已卸载、文件已落盘
    assert view["swap"]["reclaimed_pages"] == 0
    assert engine.snapshot()["cache"]["used_pages"] == used_before
    assert view["swap"]["resident_pages"] == 2
    assert os.path.exists(engine.swap.path_for(1))

    # 恢复时两页都应直接复用仍驻留且未改动的原帧，从文件补齐 0 页
    restored = engine.swap_in_branch(1)
    assert restored["swap_in"] == {
        "reused_resident_pages": 2, "restored_from_file_pages": 0}
    assert engine.verify_branch(1)["consistent"] is True


def test_checksum_detects_recycled_frame_with_new_content(engine):
    engine.create_branches(PROMPT, count=2)
    table_before = list(engine._branches[1].page_table)
    engine.swap_out_branch(1)
    # 关闭分支 2 释放全部帧，再 prefill 不同提示词复用同 id 帧并写入新内容
    engine.close_branch(2)
    engine.create_branches([8, 8, 8, 8, 8], count=1)
    reused_ids = set(engine._branches[3].page_table) & set(table_before)
    assert reused_ids  # 帧 id 被复用，但内容已不同

    view = engine.swap_in_branch(1)
    # 被改写的帧校验和不匹配，必须从文件重建，不能错误共享
    assert view["swap_in"]["reused_resident_pages"] == 0
    assert engine.verify_branch(1)["consistent"] is True


def test_swap_out_missing_branch_and_restore_active_branch_are_400ish(engine):
    from app.engine import BranchNotFound, EngineError
    engine.create_branches(PROMPT, count=1)
    with pytest.raises(BranchNotFound):
        engine.swap_out_branch(99)
    with pytest.raises(BranchNotFound):
        engine.swap_in_branch(99)
    with pytest.raises(EngineError):
        engine.swap_in_branch(1)  # 驻留分支无需恢复
