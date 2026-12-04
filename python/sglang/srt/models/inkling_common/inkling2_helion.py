"""Helion megakernels for the Inkling-2-Mini target-verify forward on one GPU (TP1, batch 1, DSpark verify window of
T = 8 rows): every layer visit runs as two launches, the attention block (the input attn_res mix / loop-message
controllers + input norms, the attention sublayer with its KV store, the MLP input mix + mlp_norm) and the MoE
(router, NVFP4 or MXFP8 routed experts, mlp_sconv epilogue; the last layer's also computes the model's output tail).

The kernels are Helion's pretuned_kernels/megakernels/inkling2_mini (the Helion checkout on PYTHONPATH; its README
describes them). INK_HELION=1 turns on the served set; each part's own flag (=1 / =0) overrides it:
    INK_HELION_MOE         the MoE megakernels (moe_nvfp4.py; moe_mxfp8.py for the MXFP8 layers: INK_HELION_MOE_MX,
                           default on; the last layer's output tail: INK_HELION_MOE_TAIL, default on)
    INK_HELION_ATTN_BLOCK  the attention blocks (attn_blocks.py; global layers: INK_HELION_ATTN_BLOCK_GLOBAL, the
                           first layer's first visit: INK_HELION_ATTN_BLOCK_FIRST, both default on); needs
                           INK_HELION_GLUE
    INK_HELION_GLUE        the layer-input glue kernels (glue.py) where a block does not apply
    INK_HELION_ATTN_LAYER  the attention sublayer kernel (attn_local.py) where a block does not apply; INK_AL_KVSTORE:
                           it stores the new K/V rows itself
    INK_HELION_ATTN        the attention-core kernel (attn_core.py) inside the stock attention where neither applies
"""

import os

import torch


def _flag(name):
    """A part's switch: its own variable when set (1 / 0), else INK_HELION (the served set)."""
    own = os.environ.get(name)
    return own == "1" if own is not None else os.environ.get("INK_HELION") == "1"


ENABLED = _flag("INK_HELION_MOE")
VERIFY_ROWS = 8
MMA_ROWS = 16
TOPK = 8
SLOTS = 64
TMA_MOE = "w13f,w13sf,xqf,xsf,w2f,w2sf,zqf,zsf"


class _MoeRunner:
    """Workspaces shared by every layer (the layers run one after another) and the one kernel they all bind."""

    def __init__(self, hidden, inter, experts, device):
        z = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=device)  # noqa: E731
        T, R = VERIFY_ROWS, MMA_ROWS
        self.hidden, self.inter, self.experts = hidden, inter, experts
        self.logit_part = z(hidden // 128, R, experts)
        self.ids = z(T * TOPK, dtype=torch.int32)
        self.gammas = z(T * TOPK)
        self.xq = z(R, hidden // 2, dtype=torch.uint8)
        self.xs = z(R, hidden // 16, dtype=torch.uint8)
        self.x_amax = z(R)
        self.h = z(SLOTS, 2 * inter // 128, T, 64, dtype=torch.bfloat16)
        self.zq = z(SLOTS, R, inter // 2, dtype=torch.uint8)
        # rows padded to 80 bytes: TMA strides are 16-byte multiples
        self.zs = z(SLOTS, R, inter // 16 + 8, dtype=torch.uint8)
        self.z_amax = z(SLOTS, R)
        self.rows = z(T * TOPK, hidden, dtype=torch.bfloat16)
        self.zero_partial = None
        self.kernel = None

    def args(
        self,
        moe,
        x,
        out,
        attention,
        partial,
        conv_w,
        conv_cache,
        conv_slot,
        conv_mask,
        window,
    ):
        ex, gate = moe.experts, moe.gate
        E, H, I = self.experts, self.hidden, self.inter
        return (
            x.contiguous(),
            gate.weight.view(E, H // 128, 128).permute(1, 0, 2),
            gate.bias,
            self.logit_part,
            self.ids,
            self.gammas,
            ex.w13_weight.view(E, 2 * I // 128, 128, H // 2),
            ex.w13_scale.view(torch.uint8).view(
                E, 2 * I // 128, (H // 16) * 128 // 256, 256
            ),
            ex.w13_amax,
            ex.w13_outer_scale_denominator.view(1),
            ex.w2_weight.view(E, H // 128, 128, I // 2),
            ex.w2_scale.view(torch.uint8).view(
                E, H // 128, (I // 16) * 128 // 256, 256
            ),
            ex.w2_amax,
            ex.w2_outer_scale_denominator.view(1),
            self.xq,
            self.xs,
            self.x_amax,
            self.h,
            self.zq,
            self.zs,
            self.z_amax,
            self.rows,
            attention,
            partial,
            conv_w,
            conv_cache,
            conv_slot,
            conv_mask,
            window,
            out,
            float(ex.gate_cap),
            float(ex.up_cap),
            float(gate.route_scale),
        )

    def kernel_for(self, args, tail=False):
        if self.kernel is None:
            from pretuned_kernels.megakernels.inkling2_mini import moe_nvfp4
            from pretuned_kernels.megakernels.inkling2_small._config import (
                variant_kernel,
            )

            self.kernel = variant_kernel(
                moe_nvfp4._ink_mini_moe_nvfp4, args, "moe_nvfp4", TMA_MOE
            )
        return self.kernel

    def __call__(self, moe, sconv, x, attention, partial, forward_batch, tail=None):
        out = torch.empty(
            (VERIFY_ROWS, self.hidden), dtype=torch.bfloat16, device=x.device
        )
        if (
            partial is None
        ):  # block boundary: attention + conv, which partial = 0 reproduces exactly
            if self.zero_partial is None:
                self.zero_partial = torch.zeros_like(out)
            partial = self.zero_partial
        meta = sconv._conv_state(forward_batch).precomputed
        args = self.args(
            moe,
            x,
            out,
            attention,
            partial,
            sconv._weight_2d(),
            sconv._sconv_cache(),
            meta["safe_idx"],
            meta["cache_mask"],
            sconv._intermediate_window(),
        )
        if (
            tail is not None
        ):  # the last layer: the output tail (T root) into the final hidden
            global _FINAL_HIDDEN
            _FINAL_HIDDEN = torch.empty(
                (VERIFY_ROWS, self.hidden), dtype=torch.bfloat16, device=x.device
            )
            n = len(args) - 3
            args = (*args[:n], *tail[0], _FINAL_HIDDEN, *args[n:], *tail[1])
        self.kernel_for(args, tail is not None)(*args)
        return out


TMA_MOE_MX = "w13,w13_s,w2,w2_s,xq,zq,xsf,zsf"


class _MxMoeRunner(_MoeRunner):
    """moe_mxfp8.py's workspaces (the MXFP8 layers) and kernel; each layer's swizzled scale copy (mx_scales) is made
    once, on the layer's first call (before graph capture: the warm-up runs every layer)."""

    def __init__(self, hidden, inter, experts, device):
        z = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=device)  # noqa: E731
        T, R = VERIFY_ROWS, MMA_ROWS
        self.hidden, self.inter, self.experts = hidden, inter, experts
        self.steps2 = -(-inter // 256)
        self.logit_part = z(hidden // 128, R, experts)
        self.ids = z(T * TOPK, dtype=torch.int32)
        self.gammas = z(T * TOPK)
        self.xq = z(R, hidden // 256, 256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.xs4 = z(hidden // 256, R, 8, dtype=torch.uint8)
        self.zq = z(SLOTS, R, self.steps2, 256, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        self.zs4 = z(SLOTS, self.steps2, R, 8, dtype=torch.uint8)
        self.rows = z(T * TOPK, hidden, dtype=torch.bfloat16)
        self.zero_partial = None
        self.kernel = None
        self.tail_kernel = None
        self.scales = {}

    def args(
        self,
        moe,
        x,
        out,
        attention,
        partial,
        conv_w,
        conv_cache,
        conv_slot,
        conv_mask,
        window,
    ):
        from pretuned_kernels.megakernels.inkling2_mini.moe_mxfp8 import mx_scales

        ex, gate = moe.experts, moe.gate
        E, H, I = self.experts, self.hidden, self.inter
        sw = self.scales.get(id(ex))
        if sw is None:
            sw = self.scales[id(ex)] = (
                mx_scales(ex.w13_scale.view(torch.uint8), H // 256),
                mx_scales(ex.w2_scale.view(torch.uint8), self.steps2),
            )
        return (
            x.contiguous(),
            gate.weight.view(E, H // 128, 128).permute(1, 0, 2),
            gate.bias,
            self.logit_part,
            self.ids,
            self.gammas,
            ex.w13_weight.view(E, 2 * I // 128, 128, H // 256, 256),
            sw[0],
            ex.w2_weight.view(E, H // 128, 128, I),
            sw[1],
            self.xq,
            self.xs4,
            self.zq,
            self.zs4,
            self.rows,
            attention,
            partial,
            conv_w,
            conv_cache,
            conv_slot,
            conv_mask,
            window,
            out,
            float(ex.gate_cap),
            float(ex.up_cap),
            float(gate.route_scale),
        )

    def kernel_for(self, args, tail=False):
        kernel = self.tail_kernel if tail else self.kernel
        if kernel is None:
            from pretuned_kernels.megakernels.inkling2_mini import moe_mxfp8, moe_tail
            from pretuned_kernels.megakernels.inkling2_small._config import (
                variant_kernel,
            )

            fn = (
                moe_tail._ink_mini_moe_mxfp8_tail
                if tail
                else moe_mxfp8._ink_mini_moe_mxfp8
            )
            kernel = variant_kernel(fn, args, "moe_mxfp8", TMA_MOE_MX)
            if tail:
                self.tail_kernel = kernel
            else:
                self.kernel = kernel
        return kernel


_RUNNERS = {}
MX_ENABLED = os.environ.get("INK_HELION_MOE_MX", "1") == "1"


def layer_applies(moe, x, forward_batch):
    ex = moe.experts
    return (
        ENABLED
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and x.shape[0] == VERIFY_ROWS
        and (
            ex.w13_weight.dtype == torch.uint8
            or (MX_ENABLED and ex.w13_weight.dtype == torch.float8_e4m3fn)
        )
        and ex.ep_size == 1
        and moe.gate.topk == TOPK
    )


_FINAL_HIDDEN = None
TAIL_ENABLED = os.environ.get("INK_HELION_MOE_TAIL", "1") == "1"


def tail_args(layer, state):
    """The last layer's output-tail arguments of the MXFP8 MoE kernel (blocks, output query, final norm weight;
    t_src, eps), or None (then the model computes its output itself)."""
    norm = layer._helion_final_norm[0]
    blocks = list(state.blocks)
    if not (
        TAIL_ENABLED
        and layer.mlp.experts.w13_weight.dtype == torch.float8_e4m3fn
        and 1 <= len(blocks) <= 4
    ):
        return None
    if norm.pre_weight is not None or not state.attn_res.normalize_values:
        return None
    hidden = state.partial.shape[1]
    q = state.attn_res.scaled_query("output", 0)
    if q is None:
        q = state.attn_res.output_query.float() * hidden**-0.5
    srcs = [*blocks, *([blocks[0]] * (4 - len(blocks)))]
    return (*srcs, q.reshape(1, hidden), norm.weight.view(1, hidden)), (
        len(blocks),
        float(norm.eps),
    )


def take_final_hidden():
    """The final hidden the last layer's MoE kernel computed (once), else None."""
    global _FINAL_HIDDEN
    h, _FINAL_HIDDEN = _FINAL_HIDDEN, None
    return h


def moe_layer(moe, sconv, x, attention, partial, forward_batch, tail=None):
    """Router + NVFP4 / MXFP8 routed experts + mlp_sconv epilogue of the verify rows: the layer's next partial
    (partial + attention + conv(MoE), or attention + conv(MoE) at a block boundary)."""
    ex = moe.experts
    dtype = ex.w13_weight.dtype
    runner = _RUNNERS.get(dtype)
    if runner is None:
        cls, inter = (
            (_MoeRunner, ex.w2_weight.shape[2] * 2)
            if dtype == torch.uint8
            else (_MxMoeRunner, ex.w2_weight.shape[2])
        )
        runner = _RUNNERS[dtype] = cls(
            x.shape[1], inter, ex.w13_weight.shape[0], x.device
        )
    return runner(moe, sconv, x, attention, partial, forward_batch, tail)


ATTN_ENABLED = _flag("INK_HELION_ATTN")
ATTN_SPLITS = 16
TMA_ATTN = "k_cache,v_cache"


class _AttnRunner:
    def __init__(self, heads_q, heads_k, head_dim, device):
        z = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=device)  # noqa: E731
        self.o = z(heads_k, ATTN_SPLITS, 32, head_dim)
        self.m = z(heads_k, ATTN_SPLITS, 32)
        self.l = z(heads_k, ATTN_SPLITS, 32)
        self.kernels = {}

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        page_table,
        seqlens,
        rel_bias,
        scale,
        window_left,
        epilogue,
    ):
        gate, sinks = epilogue.keywords["gate"], epilogue.keywords["sinks"]
        out = torch.empty(
            (q.shape[0], q.shape[1] * q.shape[2]), dtype=gate.dtype, device=q.device
        )
        wl = window_left if window_left is not None else 1 << 30
        args = (
            q,
            k_cache,
            v_cache,
            page_table[0],
            seqlens,
            rel_bias,
            gate,
            sinks,
            self.o,
            self.m,
            self.l,
            out,
            float(scale),
            wl,
        )
        kernel = self.kernels.get(wl)
        if kernel is None:
            from pretuned_kernels.megakernels.inkling2_mini import attn_core
            from pretuned_kernels.megakernels.inkling2_small._config import (
                variant_kernel,
            )

            kernel = self.kernels[wl] = variant_kernel(
                attn_core._ink_mini_attn_core, args, "attn", TMA_ATTN
            )
        kernel(*args)
        return out


_ATTN = None


def attn_applies(q, forward_batch):
    return (
        ATTN_ENABLED
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and q.shape[0] == VERIFY_ROWS
    )


def attn_core(
    q, k_cache, v_cache, page_table, seqlens, rel_bias, scale, window_left, epilogue
):
    """Paged verify attention with the compact relative bias + gate-sink: the gated output [T, Hq * D]."""
    global _ATTN
    if _ATTN is None:
        _ATTN = _AttnRunner(q.shape[1], k_cache.shape[2], q.shape[2], q.device)
    return _ATTN(
        q, k_cache, v_cache, page_table, seqlens, rel_bias, scale, window_left, epilogue
    )


GLUE_ENABLED = _flag("INK_HELION_GLUE")
GLUE_PARTS = 18
TMA_GLUE = "down,gain_forget"
_GLUE_FLAT = {"block_sizes": [], "num_warps": 8, "num_stages": 1, "pid_type": "flat"}


class _GlueRunner:
    """Workspaces by (destination queries, outputs) and one kernel per variant (source count, outputs, loop)."""

    def __init__(self, hidden, rank, device):
        self.hidden, self.rank, self.device = hidden, rank, device
        self.zero = torch.zeros(
            (VERIFY_ROWS, hidden), dtype=torch.bfloat16, device=device
        )
        self.ws = {}
        self.kernels = {}

    def _workspace(self, nq, no):
        if (nq, no) not in self.ws:
            z = lambda *s, dtype=torch.float32: torch.zeros(
                s, dtype=dtype, device=self.device
            )  # noqa: E731
            T, R, H = VERIFY_ROWS, MMA_ROWS, self.hidden
            self.ws[nq, no] = dict(
                dest=z(nq, T, H),
                msg=z(no, T, H),
                mixed=z(no, T, H),
                normed_d=z(nq, R, H, dtype=torch.bfloat16),
                normed_m=z(no, R, H, dtype=torch.bfloat16),
                hid=z(no, GLUE_PARTS, R, self.rank),
                sq=z(no, T, 16),
            )
        return self.ws[nq, no]

    def __call__(
        self,
        blocks,
        partial,
        addend,
        query,
        norm_w,
        eps,
        msg_blocks=None,
        msg_query=None,
        ctrl=None,
        out=None,
    ):
        """query [Q, H] fp32 scaled; norm_w [O, H]; ctrl (down, interleaved gain/forget) [O, ...]: out [O, T, H]."""
        no = norm_w.shape[0]
        if out is None:
            out = torch.empty(
                (no, VERIFY_ROWS, self.hidden),
                dtype=torch.bfloat16,
                device=partial.device,
            )
        n_src = len(blocks)
        srcs = [*blocks, *([partial] * (4 - n_src))]
        addend = self.zero if addend is None else addend
        loop = msg_blocks is not None
        if not loop:
            args = (*srcs, partial, addend, query, norm_w, out, n_src, float(eps))
        else:
            ws = self._workspace(query.shape[0], no)
            args = (
                *srcs,
                partial,
                addend,
                query,
                msg_blocks[0],
                msg_blocks[1],
                msg_query,
                *ctrl,
                norm_w,
                ws["dest"],
                ws["msg"],
                ws["normed_d"],
                ws["normed_m"],
                ws["hid"],
                ws["mixed"],
                ws["sq"],
                out,
                n_src,
                float(eps),
            )
        key = (n_src, loop, query.shape[0], no)
        kernel = self.kernels.get(key)
        if kernel is None:
            import helion
            from pretuned_kernels.megakernels.inkling2_mini import glue
            from pretuned_kernels.megakernels.inkling2_small._config import (
                variant_kernel,
            )

            if loop:
                kernel = variant_kernel(
                    glue._ink_mini_glue_loop, args, "attn", TMA_GLUE
                )
            else:
                kernel = helion.kernel(
                    glue._ink_mini_glue,
                    config=helion.Config(**_GLUE_FLAT),
                    backend="gluon",
                    static_shapes=True,
                    ignore_warnings=[helion.exc.TensorOperationInWrapper],
                )
            self.kernels[key] = kernel
        kernel(*args)
        return out


_GLUE = None
_QKV_NORM_W = {}


def glue_applies(x, forward_batch):
    return (
        GLUE_ENABLED
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and x.shape[0] == VERIFY_ROWS
    )


def _glue(layer, x):
    global _GLUE
    if _GLUE is None:
        _GLUE = _GlueRunner(x.shape[1], layer.config.loop_config["gate_rank"], x.device)
    return _GLUE


_GAIN_FORGET = {}


def _messages(layer, messages, rows):
    rel = layer.layer_id - layer.config.loop_core_layers.start
    down, gain, forget = layer.controller_weights
    key = (layer.layer_id, rows.start)
    gf = _GAIN_FORGET.get(key)
    if gf is None:  # the gain and forget rows interleaved: one dot gives both
        g, f = gain[rows], forget[rows]
        gf = _GAIN_FORGET[key] = torch.stack([g, f], dim=2).reshape(
            g.shape[0], 2 * g.shape[1], g.shape[2]
        )
    ctrl = (down[rows], gf)
    return dict(
        msg_blocks=messages.blocks,
        msg_query=messages.scaled_queries[rel, rows],
        ctrl=ctrl,
    )


def mlp_input(layer, state, attention, messages):
    """attn_res of the MLP input [+ the loop message controller] + mlp_norm of the verify rows (bf16 [T, H])."""
    boundary = state.attn_res.is_block_boundary(layer.layer_id)
    blocks = [*state.blocks, state.partial] if boundary else state.blocks
    partial = attention if boundary else state.partial
    addend = None if boundary else attention
    query = layer._scaled_attn_res_query(state, "mlp").view(1, -1)
    norm = layer.mlp_norm
    extra = {} if messages is None else _messages(layer, messages, slice(3, 4))
    return _glue(layer, attention)(
        blocks, partial, addend, query, norm.weight.view(1, -1), norm.eps, **extra
    )[0]


def attention_input(layer, state, messages, out=None):
    """attn_res of the attention input streams [+ the loop message controllers] + their input norms: the normalized
    q / k / v inputs [3, T, H] (bf16), or a local layer's single input [T, H] without messages."""
    query = layer._scaled_attn_res_query(state, "attn").view(-1, state.partial.shape[1])
    if layer.is_local:
        norm_w, eps = layer.attn_norm.weight.view(1, -1), layer.attn_norm.eps
        if messages is not None:
            norm_w = norm_w.expand(3, -1)
    else:
        norm_w = _QKV_NORM_W.get(layer.layer_id)
        if norm_w is None:
            norm_w = _QKV_NORM_W[layer.layer_id] = torch.stack(
                [
                    layer.q_input_norm.weight,
                    layer.k_input_norm.weight,
                    layer.v_input_norm.weight,
                ]
            )
        eps = layer.q_input_norm.eps
    extra = {} if messages is None else _messages(layer, messages, slice(0, 3))
    if out is not None:
        out = out[: norm_w.shape[0], :VERIFY_ROWS]
    out = _glue(layer, state.partial)(
        state.blocks, state.partial, None, query, norm_w, eps, out=out, **extra
    )
    return out[0] if out.shape[0] == 1 else out


ATTN_LAYER_ENABLED = _flag("INK_HELION_ATTN_LAYER")
AL_K_SPLITS = 2
AL_PAGES = 16
TMA_ATTN_LAYER = "w_qkvr,wo"
BLOCK_ENABLED = _flag("INK_HELION_ATTN_BLOCK")
BLOCK_FIRST = os.environ.get("INK_HELION_ATTN_BLOCK_FIRST", "1") == "1"
BLOCK_GLOBAL = os.environ.get("INK_HELION_ATTN_BLOCK_GLOBAL", "1") == "1"
AL_KV_STORE = _flag("INK_AL_KVSTORE")  # the kernel stores the new K/V rows itself
_AL_CONFIG = {
    "block_sizes": [],
    "num_warps": 8,
    "num_stages": 3,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "cross_loop_claim_groups": True,
}


class _AttnLayerRunner:
    """Workspaces of the local attention sublayer megakernel (attn_local.py) and its kernels by stream count."""

    def __init__(self, attn, hidden, device):
        z = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=device)  # noqa: E731
        T, R = VERIFY_ROWS, MMA_ROWS
        hk, hq, d = attn.num_tp_kv_heads, attn.num_tp_heads, attn.head_dim
        n = attn.kvqr.weight.shape[0]
        self.x = z(
            3, R, hidden, dtype=torch.bfloat16
        )  # the attention input streams (rows past T stay zero)
        self.part = z(AL_K_SPLITS, R, n)
        self.q_ws = z(T, hk, 4, d, dtype=torch.bfloat16)
        self.rel_ws = z(T, hq, attn.rel_extent, dtype=torch.bfloat16)
        self.att_ws = z(hk, AL_PAGES, 4 * T, d)
        self.lse_ws = z(hk, AL_PAGES, 4 * T)
        self.kv_new = z(2, R, hk, d, dtype=torch.bfloat16)
        self.att_new = z(hk, 4 * T, d)
        self.lse_new = z(hk, 4 * T)
        self.o_parts = hk  # a KV group's heads a wo K part
        self.o_in = z(R, self.o_parts, hq * d // self.o_parts, dtype=torch.bfloat16)
        self.part_o = z(self.o_parts, R, hidden)
        self.dyn_part = z(
            AL_K_SPLITS, R, 2 * hk * 4
        )  # a global layer's dynamic conv weight partials
        self.kernels = {}


_AL = None


def attn_layer_applies(layer, forward_batch):
    return (
        ATTN_LAYER_ENABLED
        and layer.is_local
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and layer.attn.fused_decode_prologue
    )


def attn_layer_buffer(layer, hidden, device):
    """The [3, 16, H] stream buffer the attention input should be written into (rows T.. stay zero)."""
    global _AL
    if _AL is None:
        _AL = _AttnLayerRunner(layer.attn, hidden, device)
    return _AL.x


_WKV = {}


def _wkv(attn):
    """A global layer's k_sconv / v_sconv weight_proj stacked [2 Hk W, H] (the kernel's PD reads both)."""
    w = _WKV.get(id(attn))
    if w is None:
        w = _WKV[id(attn)] = torch.cat(
            [attn.k_sconv.weight_proj, attn.v_sconv.weight_proj]
        ).contiguous()
    return w


def _attn_args(layer, forward_batch, pass_idx, x, store_kv):
    """The attention sublayer megakernel's arguments (attn_local's signature, x the input streams) and the pool
    store that writes the new K/V rows when the kernel does not."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
    from sglang.srt.model_executor.forward_context import get_attn_backend

    attn = layer.attn
    al = _AL
    index = attn.pass_attn_index[pass_idx]
    radix = (
        attn.attn[index] if isinstance(attn.attn, torch.nn.ModuleList) else attn.attn
    )
    with (
        attn.k_sconv.state_layer_override(attn.conv_layer_ids[pass_idx]),
        attn.v_sconv.state_layer_override(attn.conv_layer_ids[pass_idx]),
    ):
        kv_meta = attn.k_sconv._conv_state(forward_batch).precomputed
        k_cc, v_cc = attn.k_sconv._sconv_cache(), attn.v_sconv._sconv_cache()
        k_win, v_win = (
            attn.k_sconv._intermediate_window(),
            attn.v_sconv._intermediate_window(),
        )
        if attn.is_local:
            k_w, v_w = attn.k_sconv._weight_2d(), attn.v_sconv._weight_2d()
        else:  # dynamic convs: the static weight by lag, the projections stacked
            k_w, v_w = attn.k_sconv.static_w, attn.v_sconv.static_w
    sconv = layer.attn_sconv
    a_meta = sconv._conv_state(forward_batch).precomputed
    fa = get_attn_backend().full_attn_backend
    md = fa.forward_metadata
    key_cache, value_cache = fa.get_paged_mha_kv_cache(radix)
    swa = attn.is_local and fa.use_sliding_window_kv_pool
    page_table = md.swa_page_table if swa else md.page_table
    # The new rows' physical slots in the cache the kernel reads (the window sub-pool's write ids under an SWA pool).
    kv_loc = md.swa_out_cache_loc if swa else forward_batch.out_cache_loc
    out = torch.empty((VERIFY_ROWS, x.shape[2]), dtype=torch.bfloat16, device=x.device)
    hidden = x.shape[2]
    dyn = (
        ()
        if attn.is_local
        else (_wkv(attn).view(-1, AL_K_SPLITS, hidden // AL_K_SPLITS), al.dyn_part)
    )
    tau = (
        ()
        if attn.is_local
        else (
            (float(attn.log_scaling_n_floor), float(attn.log_scaling_alpha))
            if attn.log_scaling_n_floor is not None
            else (1.0, 0.0)
        )
    )
    args = (
        x,
        attn.kvqr.weight.view(-1, AL_K_SPLITS, hidden // AL_K_SPLITS),
        al.part,
        *dyn,
        k_w,
        v_w,
        k_cc,
        v_cc,
        k_win,
        v_win,
        kv_meta["safe_idx"],
        kv_meta["cache_mask"],
        attn.q_l2_clip.scale,
        attn.rel_l2_clip.scale,
        attn.rel_logits_proj.proj,
        key_cache,
        value_cache,
        page_table[0],
        md.cache_seqlens_int32,
        kv_loc,
        al.q_ws,
        al.rel_ws,
        al.att_ws,
        al.lse_ws,
        al.kv_new,
        al.att_new,
        al.lse_new,
        al.o_in,
        attn.wo_ud.weight.view(hidden, al.o_parts, -1),
        al.part_o,
        sconv._weight_2d(),
        sconv._sconv_cache(),
        sconv._intermediate_window(),
        a_meta["safe_idx"],
        a_meta["cache_mask"],
        out,
        float(attn.q_l2_clip.threshold),
        float(attn.rel_l2_clip.threshold),
        float(attn.q_l2_clip.eps),
        float(attn.v_norm.eps),
        store_kv,
        *tau,
    )

    def pool_store():
        fa.kv_layers.layer(radix.layer_id).store(
            radix,
            KVWriteLoc.for_layer(
                forward_batch,
                radix,
                window_locs=window_write_locs(fa.runner_ids, md.swa_out_cache_loc),
            ),
            al.kv_new[0, :VERIFY_ROWS],
            al.kv_new[1, :VERIFY_ROWS],
            radix.k_scale,
            radix.v_scale,
        )

    return args, out, pool_store


def _al_kernel(key, fn, args):
    kernel = _AL.kernels.get(key)
    if kernel is None:
        import tempfile

        import helion
        from pretuned_kernels.megakernels.inkling2_small._config import variant_kernel

        cfg = os.path.join(
            tempfile.gettempdir(), f"ink_mini_attn_layer_{os.getpid()}.json"
        )
        helion.Config(**_AL_CONFIG).save(cfg)
        kernel = _AL.kernels[key] = variant_kernel(fn, args, cfg, TMA_ATTN_LAYER)
    return kernel


def attn_layer(layer, attn_input, forward_batch, pass_idx):
    """The local attention sublayer of the verify rows (QKVR .. prologue .. attention .. wo_ud .. attn_sconv) in one
    launch: the layer's attention output [T, H]. attn_input is either rows of attn_layer_buffer() (the glue wrote
    them there) or tensors to copy in."""
    from pretuned_kernels.megakernels.inkling2_mini import attn_local

    from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources

    x = attn_layer_buffer(
        layer, layer.config.hidden_size, forward_batch.seq_lens.device
    )
    if isinstance(attn_input, AttentionSources):
        streams = 3
        for i, src in enumerate((attn_input.q, attn_input.k, attn_input.v)):
            if src.data_ptr() != x[i].data_ptr():
                x[i, :VERIFY_ROWS].copy_(src)
    else:
        streams = 1
        if attn_input.data_ptr() != x[0].data_ptr():
            x[0, :VERIFY_ROWS].copy_(attn_input)
    args, out, pool_store = _attn_args(
        layer, forward_batch, pass_idx, x[:streams], AL_KV_STORE
    )
    _al_kernel(streams, attn_local._ink_mini_attn_local, args)(*args)
    if not AL_KV_STORE:
        pool_store()
    return out


def attn_block_applies(layer, state, forward_batch, messages):
    """The consolidated attention block (input glue + attention sublayer + MLP input glue) serves this visit."""
    if not (BLOCK_ENABLED and glue_applies(state.partial, forward_batch)):
        return False
    if not state.blocks and not (
        layer.is_local
        and messages is None
        and BLOCK_FIRST
        and state.attn_res.is_block_boundary(layer.layer_id)
    ):
        return False  # a first visit (no attn_res block yet): the local plain block's variant, at a boundary (the
        # MLP input's attn_res then has the partial as its block source)
    if not (
        forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and layer.attn.fused_decode_prologue
    ):
        return False
    if not layer.is_local and not BLOCK_GLOBAL:
        return False
    if messages is not None and len(messages.blocks) != 2:
        return False
    boundary = state.attn_res.is_block_boundary(layer.layer_id)
    return len(state.blocks) + boundary <= 4


def attn_block(layer, state, forward_batch, pass_idx, messages):
    """The local attention block of the verify rows in one launch: (the attention output, the MLP input), both
    [T, H] bf16; the new K/V rows go into the cache from the kernel. With loop messages the glue is the controllers'
    (glue._ink_mini_glue_loop's roots on both sides)."""
    from pretuned_kernels.megakernels.inkling2_mini import attn_blocks as blk

    hidden = state.partial.shape[1]
    loop = messages is not None
    local = layer.is_local
    x = attn_layer_buffer(layer, hidden, state.partial.device)
    streams = 1 if local and not loop else 3
    args, out, _ = _attn_args(layer, forward_batch, pass_idx, x[:streams], True)
    n_t = 35 if local else 37  # the sublayer's tensor arguments (then its constexprs)
    partial, blocks = state.partial, list(state.blocks)
    n_src = len(blocks)
    srcs = [*blocks, *([partial] * (4 - n_src))]
    b_query = layer._scaled_attn_res_query(state, "mlp").view(1, hidden)
    # A first visit has no attn_res (the attention input is the partial itself): its variant reads no query.
    query = (
        layer._scaled_attn_res_query(state, "attn").view(-1, hidden)
        if blocks
        else b_query
    )
    if local:
        a_norm, a_eps = layer.attn_norm.weight.view(1, hidden), layer.attn_norm.eps
    else:
        a_norm = _QKV_NORM_W.get(layer.layer_id)
        if a_norm is None:
            a_norm = _QKV_NORM_W[layer.layer_id] = torch.stack(
                [
                    layer.q_input_norm.weight,
                    layer.k_input_norm.weight,
                    layer.v_input_norm.weight,
                ]
            )
        a_eps = layer.q_input_norm.eps
    boundary = state.attn_res.is_block_boundary(layer.layer_id)
    b_blocks = [*blocks, partial] if boundary else blocks
    b_src = len(b_blocks)
    b_srcs = [*b_blocks, *([partial] * (4 - b_src))]
    mlp_norm = layer.mlp_norm.weight.view(1, hidden)
    consts = (n_src, b_src, boundary, float(a_eps), float(layer.mlp_norm.eps))
    if not loop:
        mlp_in = torch.empty(
            (VERIFY_ROWS, hidden), dtype=torch.bfloat16, device=partial.device
        )
        full = (
            *srcs,
            partial,
            query,
            a_norm,
            *args[:n_t],
            *b_srcs,
            partial,
            b_query,
            mlp_norm,
            mlp_in,
            *args[n_t:],
            *consts,
        )
        fn = (
            (blk._ink_mini_attn_block if blocks else blk._ink_mini_attn_block_first)
            if local
            else blk._ink_mini_attn_block_global
        )
        _al_kernel((fn.__name__, n_src, b_src, boundary), fn, full)(*full)
        return out, mlp_in
    glue = _glue(layer, partial)
    f_msg = _messages(layer, messages, slice(0, 3))
    b_msg = _messages(layer, messages, slice(3, 4))
    m0, m1 = f_msg["msg_blocks"]
    fw = glue._workspace(query.shape[0], 3)
    bw = glue._workspace(1, 1)
    ws = lambda w: (
        w["dest"],
        w["msg"],
        w["normed_d"],
        w["normed_m"],
        w["hid"],
        w["mixed"],
        w["sq"],
    )  # noqa: E731
    mlp_in = torch.empty(
        (1, VERIFY_ROWS, hidden), dtype=torch.bfloat16, device=partial.device
    )
    full = (
        *srcs,
        partial,
        glue.zero,
        query,
        m0,
        m1,
        f_msg["msg_query"],
        *f_msg["ctrl"],
        a_norm.expand(3, hidden),
        *ws(fw),
        *args[:n_t],
        *b_srcs,
        partial,
        b_query,
        b_msg["msg_query"],
        *b_msg["ctrl"],
        mlp_norm,
        *ws(bw),
        mlp_in,
        *args[n_t:],
        *consts,
    )
    fn = (
        blk._ink_mini_attn_block_loop if local else blk._ink_mini_attn_block_global_loop
    )
    _al_kernel((fn.__name__, n_src, b_src, boundary), fn, full)(*full)
    return out, mlp_in[0]
