"""分支换出文件存储。

换出的分支把每条逻辑页（一帧的 K/V 内容）序列化到本地文件，
恢复时逐页读回。文件格式自描述、不依赖 pickle：

::

    magic(8B) | header_len(4B, uint32 LE) | header(JSON) | page blocks...

每个 page block 依次为：k 原始字节、v 原始字节（均为 little-endian float32，
长度 = fill * n_heads * head_dim * 4），并在 header 中记录每帧的
物理帧 id、fill 与内容 SHA-256，恢复时据此判断原帧是否仍可直接共享。

存储层只负责字节读写与完整性校验，不接触分页缓存；所有磁盘/格式问题
统一抛 :class:`SwapIOError`，由引擎决定“保持换出、可重试”的语义。
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"KVSWAP01"
VERSION = 1
_HEADER_LEN = struct.Struct("<I")


class SwapIOError(RuntimeError):
    """换出文件写入、读取或校验失败。"""


@dataclass(frozen=True)
class StoredPage:
    """文件中一条逻辑页的恢复数据，形状 (n_layers, fill, n_heads, head_dim)。"""

    frame_id: int
    fill: int
    checksum: str
    k: np.ndarray
    v: np.ndarray


class SwapStore:
    def __init__(self, directory, n_layers: int, n_heads: int, head_dim: int):
        self.directory = os.fspath(directory)
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim

    # ------------------------------------------------------------------ #
    # 路径
    # ------------------------------------------------------------------ #
    def path_for(self, branch_id: int) -> str:
        return os.path.join(self.directory, f"branch_{branch_id}.swap")

    def _ensure_dir(self) -> None:
        try:
            os.makedirs(self.directory, exist_ok=True)
        except OSError as exc:  # pragma: no cover - 取决于挂载环境
            raise SwapIOError(f"无法创建换出目录 {self.directory}: {exc}") from exc

    # ------------------------------------------------------------------ #
    # 写盘：临时文件 + 原子 rename，失败不留半成品
    # ------------------------------------------------------------------ #
    def write(self, branch_id: int, page_size: int, pages: list[StoredPage]) -> str:
        self._ensure_dir()
        final = self.path_for(branch_id)
        tmp = final + ".tmp"
        header = {
            "version": VERSION,
            "branch_id": branch_id,
            "page_size": page_size,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "head_dim": self.head_dim,
            "pages": [
                {"frame_id": p.frame_id, "fill": p.fill, "checksum": p.checksum}
                for p in pages
            ],
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        try:
            with open(tmp, "wb") as fh:
                fh.write(MAGIC)
                fh.write(_HEADER_LEN.pack(len(header_bytes)))
                fh.write(header_bytes)
                for p in pages:
                    expected = (self.n_layers, p.fill, self.n_heads, self.head_dim)
                    if p.k.shape != expected or p.v.shape != expected:
                        raise SwapIOError(
                            f"分支 {branch_id} 页 {p.frame_id} 的 K/V 形状与约定不符")
                    fh.write(np.ascontiguousarray(p.k, dtype="<f4").tobytes())
                    fh.write(np.ascontiguousarray(p.v, dtype="<f4").tobytes())
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except OSError as exc:
            self._silent_unlink(tmp)
            raise SwapIOError(
                f"分支 {branch_id} 换出写盘失败：{exc}（分支继续保留在内存）") from exc
        except SwapIOError:
            self._silent_unlink(tmp)
            raise
        return final

    # ------------------------------------------------------------------ #
    # 读盘：任何损坏/不匹配都抛 SwapIOError，调用方保证此时尚未改动页池
    # ------------------------------------------------------------------ #
    def read(self, branch_id: int) -> tuple[int, list[StoredPage]]:
        path = self.path_for(branch_id)
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as exc:
            raise SwapIOError(
                f"分支 {branch_id} 换出文件读取失败：{exc}（分支保持换出，可重试）"
            ) from exc

        if len(blob) < len(MAGIC) + _HEADER_LEN.size or blob[: len(MAGIC)] != MAGIC:
            raise SwapIOError(f"分支 {branch_id} 换出文件魔数不合法，文件已损坏")
        off = len(MAGIC)
        (header_len,) = _HEADER_LEN.unpack_from(blob, off)
        off += _HEADER_LEN.size
        if off + header_len > len(blob):
            raise SwapIOError(f"分支 {branch_id} 换出文件头部被截断")
        try:
            header = json.loads(blob[off:off + header_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SwapIOError(f"分支 {branch_id} 换出文件头部无法解析") from exc
        off += header_len

        if header.get("version") != VERSION:
            raise SwapIOError(
                f"分支 {branch_id} 换出文件版本 {header.get('version')} 不受支持")
        for key, expected in (
            ("n_layers", self.n_layers),
            ("n_heads", self.n_heads),
            ("head_dim", self.head_dim),
        ):
            if header.get(key) != expected:
                raise SwapIOError(
                    f"分支 {branch_id} 换出文件 {key}={header.get(key)} "
                    f"与当前缓存 {expected} 不一致，拒绝恢复")
        page_size = int(header["page_size"])
        page_infos = header.get("pages")
        if not isinstance(page_infos, list) or not page_infos:
            raise SwapIOError(f"分支 {branch_id} 换出文件没有任何逻辑页")

        per_slot = self.n_layers * self.n_heads * self.head_dim * np.dtype("<f4").itemsize
        pages: list[StoredPage] = []
        try:
            for info in page_infos:
                fill = int(info["fill"])
                frame_id = int(info["frame_id"])
                if not (0 < fill <= page_size):
                    raise SwapIOError(
                        f"分支 {branch_id} 换出页 {frame_id} fill={fill} 非法")
                nbytes = fill * per_slot
                if off + 2 * nbytes > len(blob):
                    raise SwapIOError(
                        f"分支 {branch_id} 换出文件数据被截断（页 {frame_id}）")
                page_shape = (self.n_layers, fill, self.n_heads, self.head_dim)
                count = self.n_layers * fill * self.n_heads * self.head_dim
                k = np.frombuffer(blob, dtype="<f4", count=count,
                                  offset=off).reshape(page_shape).copy()
                off += nbytes
                v = np.frombuffer(blob, dtype="<f4", count=count,
                                  offset=off).reshape(page_shape).copy()
                off += nbytes
                actual = hashlib.sha256()
                actual.update(k.tobytes())
                actual.update(v.tobytes())
                if actual.hexdigest() != info.get("checksum"):
                    raise SwapIOError(
                        f"分支 {branch_id} 换出页 {frame_id} 校验和不匹配，文件已损坏")
                pages.append(StoredPage(
                    frame_id=frame_id, fill=fill,
                    checksum=info["checksum"], k=k, v=v))
            if off != len(blob):
                raise SwapIOError(f"分支 {branch_id} 换出文件存在多余字节，已损坏")
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, SwapIOError):
                raise
            raise SwapIOError(
                f"分支 {branch_id} 换出文件结构非法：{exc}") from exc
        return page_size, pages

    # ------------------------------------------------------------------ #
    # 删除：关闭分支/重置时清理，文件不存在视为已清理
    # ------------------------------------------------------------------ #
    def delete(self, branch_id: int) -> bool:
        path = self.path_for(branch_id)
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            # 清理失败不应阻塞分支关闭；残留文件下次同 id 换出时会被原子覆盖
            raise SwapIOError(
                f"分支 {branch_id} 换出文件清理失败：{exc}") from exc

    @staticmethod
    def _silent_unlink(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass
