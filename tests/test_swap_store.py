"""换出文件存储：写入/读回、校验和、损坏检测、清理与失败注入。"""

import os

import numpy as np
import pytest

from app.swap_store import MAGIC, StoredPage, SwapIOError, SwapStore


def make_store(tmp_path, n_layers=2, n_heads=2, head_dim=6):
    return SwapStore(str(tmp_path / "swap"), n_layers, n_heads, head_dim)


def make_pages(store, page_size=4, fills=(4, 2), seed=0):
    import hashlib
    rng = np.random.default_rng(seed)
    pages = []
    for i, fill in enumerate(fills):
        shape = (store.n_layers, fill, store.n_heads, store.head_dim)
        k = rng.standard_normal(shape).astype(np.float32)
        v = rng.standard_normal(shape).astype(np.float32)
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(k, dtype="<f4").tobytes())
        digest.update(np.ascontiguousarray(v, dtype="<f4").tobytes())
        pages.append(StoredPage(frame_id=10 + i, fill=fill,
                                checksum=digest.hexdigest(), k=k, v=v))
    return pages


def test_write_then_read_roundtrip(tmp_path):
    store = make_store(tmp_path)
    pages = make_pages(store)
    path = store.write(7, page_size=4, pages=pages)
    assert os.path.exists(path)
    assert not os.path.exists(path + ".tmp")  # 临时文件已 rename

    page_size, loaded = store.read(7)
    assert page_size == 4
    assert len(loaded) == 2
    for orig, got in zip(pages, loaded):
        assert got.frame_id == orig.frame_id
        assert got.fill == orig.fill
        assert got.checksum == orig.checksum
        np.testing.assert_array_equal(got.k, orig.k)
        np.testing.assert_array_equal(got.v, orig.v)


def test_read_missing_file_raises_swap_io(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(SwapIOError):
        store.read(123)


def test_corrupted_payload_fails_checksum_and_keeps_state(tmp_path):
    store = make_store(tmp_path)
    pages = make_pages(store)
    store.write(1, 4, pages)
    path = store.path_for(1)

    raw = bytearray(open(path, "rb").read())
    raw[-1] ^= 0xFF  # 翻转最后一个字节，破坏末页 V 的数据
    with open(path, "wb") as fh:
        fh.write(raw)

    with pytest.raises(SwapIOError):
        store.read(1)


def test_bad_magic_and_truncated_header_are_rejected(tmp_path):
    store = make_store(tmp_path)
    pages = make_pages(store)
    path = store.write(2, 4, pages)

    raw = bytearray(open(path, "rb").read())
    raw[0] = ord("X")
    with open(path, "wb") as fh:
        fh.write(raw)
    with pytest.raises(SwapIOError):
        store.read(2)

    with open(path, "wb") as fh:
        fh.write(MAGIC + b"\xff\xff")  # 头部长度声明巨大但无内容
    with pytest.raises(SwapIOError):
        store.read(2)


def test_shape_mismatch_rejected_at_write(tmp_path):
    store = make_store(tmp_path)
    bad = StoredPage(
        frame_id=0, fill=2, checksum="x",
        k=np.zeros((1, 2, 2, 6), np.float32),   # n_layers 不对
        v=np.zeros((2, 2, 2, 6), np.float32))
    with pytest.raises(SwapIOError):
        store.write(3, 4, [bad])
    assert not os.path.exists(store.path_for(3))
    assert not os.path.exists(store.path_for(3) + ".tmp")


def test_write_failure_leaves_no_file_and_branch_can_retry(tmp_path):
    store = make_store(tmp_path)
    pages = make_pages(store)
    # 把目录占位成普通文件，os.makedirs 必然失败
    blocker = tmp_path / "swap"
    blocker.write_text("not a directory")
    with pytest.raises(SwapIOError):
        store.write(4, 4, pages)

    blocker.unlink()
    path = store.write(4, 4, pages)  # 恢复后可重试成功
    assert os.path.exists(path)


def test_delete_semantics(tmp_path):
    store = make_store(tmp_path)
    store.write(9, 4, make_pages(store))
    assert store.delete(9) is True
    assert store.delete(9) is False  # 文件已不存在不报错


def test_reject_incompatible_cache_geometry(tmp_path):
    store = make_store(tmp_path, n_layers=2, n_heads=2, head_dim=6)
    store.write(5, 4, make_pages(store))
    other = SwapStore(str(tmp_path / "swap"), n_layers=3, n_heads=2, head_dim=6)
    with pytest.raises(SwapIOError):
        other.read(5)
