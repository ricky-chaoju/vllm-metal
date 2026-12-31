# SPDX-License-Identifier: Apache-2.0
"""QSA indexer keys kept in each attention page after its K/V rows.

Page ``b`` of a QSA layer holds block ``b``'s K/V rows, then one compressed key
per group of ``compress_ratio`` tokens in the block, then the raw keys of the
block's open group and the M-RoPE position of its first token. The scheduler's
block table and ``KVCacheStorage`` own those rows exactly as they own K/V.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_metal.attention.caches.storage import CacheViews

# An M-RoPE position is one int32 per temporal, height and width section.
_ROPE_POSITION_BYTES = 3 * 4


@dataclass(frozen=True, kw_only=True)
class QSAAttentionSpec(AttentionSpec):
    """AttentionSpec whose pages also hold a QSA indexer's group keys.

    A page is a whole number of index rows: the K/V bytes rounded up to a row,
    then the compressed rows, the open-group rows and a row for the open group's
    M-RoPE position.
    """

    compress_ratio: int
    index_head_dim: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.page_size_padded is None:
            rows = self.open_position_row + 1
            object.__setattr__(self, "page_size_padded", rows * self.index_row_bytes)

    @property
    def index_row_bytes(self) -> int:
        return self.index_head_dim * get_dtype_size(self.dtype)

    @property
    def compressed_row_start(self) -> int:
        """Return the first index row after the page's K/V bytes."""
        return -(-self.unpadded_page_size_bytes // self.index_row_bytes)

    @property
    def open_row_start(self) -> int:
        """Return the first open-group row, after one row per complete group."""
        return self.compressed_row_start + self.block_size // self.compress_ratio

    @property
    def open_position_row(self) -> int:
        """Return the row of the open group's first M-RoPE position."""
        return self.open_row_start + self.compress_ratio


class QSAIndexerCache:
    """Per-layer compressed and open-group index keys in the attention pages.

    Each layer's pages are viewed as one ``[num_blocks * page_rows, head_dim]``
    array, whose size spans the whole pool so gathers use 64-bit offsets.
    """

    @classmethod
    def from_upstream(cls, storage, names):
        """Bind each layer's pages as flat index rows."""
        spec = storage.specs[names[0]]
        width = spec.index_head_dim
        page_rows = spec.page_size_bytes // spec.index_row_bytes
        views, positions = [], []
        for name in names:
            pages = storage.tensors[name]
            views.append(
                torch.as_strided(
                    pages,
                    (pages.shape[0] * page_rows, width),
                    (width, 1),
                    pages.storage_offset(),
                )
            )
            page_bytes = pages.view(torch.uint8)
            positions.append(
                torch.as_strided(
                    page_bytes,
                    (pages.shape[0], _ROPE_POSITION_BYTES),
                    (spec.page_size_bytes, 1),
                    page_bytes.storage_offset()
                    + spec.open_position_row * spec.index_row_bytes,
                )
            )
        return cls(storage.views(views), storage.views(positions), spec)

    def __init__(
        self, rows: CacheViews, open_positions: CacheViews, spec: QSAAttentionSpec
    ) -> None:
        self.rows = rows
        self.open_positions = open_positions
        self._page_rows = spec.page_size_bytes // spec.index_row_bytes
        self._compressed_start = spec.compressed_row_start
        self._open_start = spec.open_row_start

    def gather_compressed(
        self, layer_idx: int, block_ids: mx.array, rows: mx.array
    ) -> mx.array:
        """Read the compressed keys at ``rows`` of pages ``block_ids``."""
        return self.rows[layer_idx][self._flat(block_ids, self._compressed_start, rows)]

    def gather_open(
        self, layer_idx: int, block_ids: mx.array, rows: mx.array
    ) -> mx.array:
        """Read the open-group raw keys at ``rows`` of pages ``block_ids``."""
        return self.rows[layer_idx][self._flat(block_ids, self._open_start, rows)]

    def write_compressed(
        self, layer_idx: int, keys: mx.array, block_ids: mx.array, rows: mx.array
    ) -> None:
        """Write compressed keys to ``rows`` of pages ``block_ids``."""
        self._write(
            layer_idx, keys, self._flat(block_ids, self._compressed_start, rows)
        )

    def write_open(
        self,
        layer_idx: int,
        keys: mx.array,
        block_ids: mx.array,
        rows: mx.array,
        *,
        after: Sequence[mx.array] = (),
    ) -> None:
        """Write open-group raw keys to ``rows`` of pages ``block_ids``.

        The write lands after ``after``, the open rows the step read, since a
        new open group reuses its page's rows.
        """
        self.rows.storage.depend(after)
        self._write(layer_idx, keys, self._flat(block_ids, self._open_start, rows))

    def gather_open_positions(self, layer_idx: int, block_ids: mx.array) -> mx.array:
        """Read the ``[n, 3]`` M-RoPE positions of the open groups in ``block_ids``."""
        return self.open_positions.gather_rows(layer_idx, block_ids).view(mx.int32)

    def write_open_positions(
        self,
        layer_idx: int,
        positions: mx.array,
        block_ids: mx.array,
        *,
        after: Sequence[mx.array] = (),
    ) -> None:
        """Write open groups' ``[n, 3]`` positions, after the reads ``after``."""
        from vllm_metal.metal import get_ops

        self.open_positions.storage.depend(after)
        self.open_positions[layer_idx] = get_ops().gdn_state_scatter(
            self.open_positions[layer_idx],
            mx.contiguous(positions.astype(mx.int32)).view(mx.uint8),
            block_ids.astype(mx.int32),
        )

    def _flat(self, block_ids: mx.array, start: int, rows: mx.array) -> mx.array:
        return block_ids * self._page_rows + start + rows

    def _write(self, layer_idx: int, keys: mx.array, flat_rows: mx.array) -> None:
        from vllm_metal.metal import get_ops

        # An index-assign on a page view would never reach the shared backing.
        self.rows[layer_idx] = get_ops().gdn_state_scatter(
            self.rows[layer_idx],
            keys.astype(self.rows[layer_idx].dtype),
            flat_rows.astype(mx.int32),
        )
