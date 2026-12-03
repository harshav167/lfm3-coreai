"""Self-contained Core AI stateful custom ops (KV cache + conv state) and MLIR lowerings.

No dependency on `coreai-models` — registers `coreai::mutable_slice_update`,
`coreai::mutable_cache_update_and_fetch`, `coreai::immutable_slice_update`,
`remove_functionalization`, and `register_stateful_lowerings`.
"""

from __future__ import annotations

import operator
from typing import Callable

import torch
from coreai._compiler.dialects import coreai
from coreai._compiler.ir import Location, Value
from torch import Tensor, fx
from torch._higher_order_ops.auto_functionalize import (
    AutoFunctionalized,
    AutoFunctionalizedV2,
)
from torch.fx.node import Argument


@torch.library.custom_op("coreai::mutable_slice_update", mutates_args=["x"])
def mutable_slice_update(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
) -> Tensor:
    begin_parts = torch.split(begin, 1, dim=0)
    end_parts = torch.split(end, 1, dim=0)
    slices = tuple(
        slice(b.item(), e.item()) for b, e in zip(begin_parts, end_parts, strict=False)
    )
    x[slices] = update
    return x.clone()


@mutable_slice_update.register_fake
def _mutable_slice_update_meta(
    x: Tensor, update: Tensor, begin: Tensor, end: Tensor
) -> Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("coreai::mutable_cache_update_and_fetch", mutates_args=["x"])
def mutable_cache_update_and_fetch(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
    layer_idx: int,
    seq_dim: int,
    seq_len: int | None,
) -> Tensor:
    update = update.unsqueeze(0)
    begin_parts = torch.split(begin, 1, dim=0)
    end_parts = torch.split(end, 1, dim=0)
    slices = tuple(
        slice(b.item(), e.item()) for b, e in zip(begin_parts, end_parts, strict=False)
    )
    x[slices] = update
    fetched = x.narrow(0, layer_idx, 1)
    if seq_len is not None:
        fetched = fetched.narrow(seq_dim, 0, seq_len)
    return fetched.squeeze(0).clone()


@mutable_cache_update_and_fetch.register_fake
def _mutable_cache_update_and_fetch_meta(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
    layer_idx: int,
    seq_dim: int,
    seq_len: int | None,
) -> Tensor:
    out_shape = list(x.shape[1:])
    if seq_len is not None:
        sd = seq_dim if seq_dim >= 0 else x.ndim + seq_dim
        out_shape[sd - 1] = seq_len
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("coreai::immutable_slice_update", mutates_args=[])
def immutable_slice_update(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
) -> Tensor:
    result = x.clone()
    begin_parts = torch.split(begin, 1, dim=0)
    end_parts = torch.split(end, 1, dim=0)
    slices = tuple(
        slice(b.item(), e.item()) for b, e in zip(begin_parts, end_parts, strict=False)
    )
    result[slices] = update
    return result


@immutable_slice_update.register_fake
def _immutable_slice_update_meta(
    x: Tensor, update: Tensor, begin: Tensor, end: Tensor
) -> Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


class KVCache:
    """5D dynamic KV cache: `(num_attn_layers, 1, n_kv_heads, max_seq, head_dim)`."""

    SEQ_DIM = 3

    def __init__(self, k_cache: Tensor, v_cache: Tensor) -> None:
        self._k_cache = k_cache
        self._v_cache = v_cache

    def update_and_fetch(
        self,
        layer_idx: int,
        offset: int,
        k: Tensor,
        v: Tensor,
        seq_len: int | None = None,
        query_len: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        if query_len is None:
            query_len = k.shape[-2]
        if seq_len is None:
            seq_len = offset + query_len
        torch._check_is_size(query_len)
        torch._check_is_size(offset)
        torch._check_is_size(seq_len)
        torch._check(query_len <= self._k_cache.size(-2))
        torch._check(offset < self._k_cache.size(-2))
        torch._check(layer_idx < self._k_cache.size(0))

        b = k.shape[0]
        n_kv = k.shape[1]
        d = k.shape[3]
        begin = torch.tensor(
            [layer_idx, 0, 0, offset, 0], dtype=torch.int32, device=k.device
        )
        end = torch.tensor(
            [layer_idx + 1, b, n_kv, offset + query_len, d],
            dtype=torch.int32,
            device=k.device,
        )
        k_out = mutable_cache_update_and_fetch(
            self._k_cache, k, begin, end, layer_idx, self.SEQ_DIM, seq_len
        )
        v_out = mutable_cache_update_and_fetch(
            self._v_cache, v, begin, end, layer_idx, self.SEQ_DIM, seq_len
        )
        return k_out, v_out


def _generate_node(target_fn: Callable) -> fx.Node:
    def _wrap(x):
        return target_fn(x)

    g = torch.fx.symbolic_trace(_wrap)
    for node in g.graph.nodes:
        if hasattr(node.target, "name") and node.target.name() == target_fn._qualname:
            return node
    raise RuntimeError(f"Could not generate node for {target_fn}")


def _autofunc_base(node: fx.Node) -> Argument:
    if isinstance(node.target, AutoFunctionalizedV2):
        return node.kwargs["_all_bases"][node.kwargs["_x_base_index"]]
    return node.kwargs["x"]


def _copy_meta(dst: fx.Node, src: fx.Node) -> None:
    if "val" in src.meta:
        dst.meta["val"] = src.meta["val"]
    dst.meta["nn_module_stack"] = src.meta.get("nn_module_stack", {})
    dst.meta["stack_trace"] = src.meta.get("stack_trace", "")
    dst.meta["source_fn_stack"] = src.meta.get("source_fn_stack", [])
    dst.stack_trace = src.stack_trace


def remove_functionalization(program: torch.export.ExportedProgram) -> None:
    """Replace torch.export auto-functionalized mutable ops with Core AI `immutable_slice_update`."""
    graph = program.graph_module.graph
    slice_afs: dict[str, fx.Node] = {}
    cache_afs: dict[str, fx.Node] = {}

    for node in graph.nodes:
        if not isinstance(node.target, (AutoFunctionalized, AutoFunctionalizedV2)):
            continue
        op_name = node.args[0].name()
        if op_name == "coreai::mutable_slice_update":
            slice_afs[node.name] = node
        elif op_name == "coreai::mutable_cache_update_and_fetch":
            cache_afs[node.name] = node
        else:
            raise AssertionError(f"Unsupported auto-functionalized op: {op_name}")

    get_items: list[fx.Node] = []
    repl_map: dict[str, fx.Node] = {}

    # 1. mutable_slice_update -> immutable_slice_update
    af_repl: dict[str, fx.Node] = {}
    for node in list(graph.nodes):
        af = next((inp for inp in node.all_input_nodes if inp.name in slice_afs), None)
        if af is None:
            continue
        if af.name in af_repl:
            snode = af_repl[af.name]
        else:
            with graph.inserting_before(node):
                snode = graph.node_copy(_generate_node(immutable_slice_update))
                if isinstance(af.target, AutoFunctionalizedV2):
                    snode.args = (
                        _autofunc_base(af),
                        af.kwargs["update"],
                        af.kwargs["begin"],
                        af.kwargs["end"],
                    )
                else:
                    snode.args = tuple(af.kwargs.values())
                _copy_meta(snode, node)
            af_repl[af.name] = snode
        node.replace_all_uses_with(snode)
        get_items.append(node)
        repl_map[node.name] = snode

    # 2. mutable_cache_update_and_fetch -> unsqueeze + immutable_slice_update + slice + squeeze
    for af in cache_afs.values():
        by_idx = {u.args[1]: u for u in af.users if u.target is operator.getitem}
        gi_fetch = by_idx.get(0)
        gi_cache = by_idx[1]
        with graph.inserting_before(af):
            upd = af.kwargs["update"]
            unsq = graph.call_function(torch.ops.aten.unsqueeze.default, args=(upd, 0))
            if "val" in upd.meta:
                unsq.meta["val"] = upd.meta["val"].unsqueeze(0)
        with graph.inserting_after(unsq):
            isu = graph.node_copy(_generate_node(immutable_slice_update))
            isu.args = (_autofunc_base(af), unsq, af.kwargs["begin"], af.kwargs["end"])
            _copy_meta(isu, gi_cache)

        if gi_fetch is not None:
            layer_idx = af.kwargs["layer_idx"]
            seq_dim = af.kwargs["seq_dim"]
            seq_len = af.kwargs["seq_len"]
            with graph.inserting_after(isu):
                sl_layer = graph.call_function(
                    torch.ops.aten.slice.Tensor, args=(isu, 0, layer_idx, layer_idx + 1)
                )
                if "val" in isu.meta:
                    sl_layer.meta["val"] = isu.meta["val"].narrow(0, layer_idx, 1)
            cur = sl_layer
            if seq_len is not None:
                with graph.inserting_after(cur):
                    sl_seq = graph.call_function(
                        torch.ops.aten.slice.Tensor, args=(cur, seq_dim, 0, seq_len)
                    )
                    if "val" in cur.meta:
                        sl_val = (
                            seq_len.meta["val"]
                            if isinstance(seq_len, fx.Node)
                            else seq_len
                        )
                        sl_seq.meta["val"] = cur.meta["val"].narrow(seq_dim, 0, sl_val)
                cur = sl_seq
            with graph.inserting_after(cur):
                sq = graph.call_function(torch.ops.aten.squeeze.dims, args=(cur, [0]))
                _copy_meta(sq, gi_fetch)
            gi_fetch.replace_all_uses_with(sq)
            get_items.append(gi_fetch)
            repl_map[gi_fetch.name] = sq

        gi_cache.replace_all_uses_with(isu)
        get_items.append(gi_cache)
        repl_map[gi_cache.name] = isu

    sig_repl: dict[int, fx.Node] = {}
    for gi in get_items:
        graph.erase_node(gi)
        for i, spec in enumerate(program.graph_signature.output_specs):
            if spec.arg.name == gi.name:
                sig_repl[i] = repl_map[gi.name]
    for af in (*slice_afs.values(), *cache_afs.values()):
        graph.erase_node(af)
    for idx, rnode in sig_repl.items():
        program.graph_signature.output_specs[idx].arg.name = rnode.name
    program.graph_module.recompile()


def _get_operand(
    values_map: dict[str, Value], node: fx.Node, idx: int, loc: Location | None = None
) -> Value:
    arg: Argument = node.args[idx]
    if isinstance(arg, fx.Node):
        return values_map[arg.name]
    if isinstance(arg, list) and any(isinstance(e, fx.Node) for e in arg):
        parts = [
            values_map[e.name] if isinstance(e, fx.Node) else coreai.constant([e])
            for e in arg
        ]
        return coreai.concat(0, parts) if len(parts) > 1 else parts[0]
    if isinstance(arg, (bool, int, float, Tensor, list)):
        data = arg.detach().cpu().numpy() if isinstance(arg, Tensor) else arg
        return coreai.constant(data, loc=loc)
    raise ValueError(f"Unsupported arg type {type(arg)} in node {node}: {arg}")


def _lower_immutable_slice_update(values_map, node, location):
    x = _get_operand(values_map, node, 0, location)
    upd = _get_operand(values_map, node, 1, location)
    begin = _get_operand(values_map, node, 2, location)
    end = _get_operand(values_map, node, 3, location)
    strides = [1] * x.type.rank
    return coreai.slice_update(x, begin, end, strides, upd)


def register_stateful_lowerings(converter) -> None:
    converter.register_torch_lowering("coreai::immutable_slice_update.default")(
        _lower_immutable_slice_update
    )
