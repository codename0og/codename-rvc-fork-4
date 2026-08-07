import linecache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel: forward pass of the time-varying all-pole (LPC) filter
#   y_t = x_t - sum_i A[t, i] * y_{t-i},   zero initial state.
# One program per batch item, sequential over time. The order-N history is
# held in individual scalar registers and the dot product is fully unrolled,
# because tl.sum (block reduction) costs ~300ns/iteration via shared memory
# while the scalar loop floor is ~36ns/iteration.
#
# Streaming: the entire filter state is the last N output samples, so it is
# carried across calls through an optional (B, N) buffer S. The kernel seeds
# its history registers from S at init and writes the tail back into S after
# the block. HAS_STATE is a compile-time flag; when False the S pointer is
# never dereferenced and the kernel is bit-identical to the stateless one.
# ---------------------------------------------------------------------------
def _make_lpc_kernel(N: int, K: int):
    """Generate an unrolled scalar kernel processing K samples per loop
    iteration. All K*N coefficient loads and K input loads are issued up-front
    (independent -> pipelined), then the K outputs are computed sequentially
    with the order-N history held in scalar registers. This hides the DRAM
    latency of the streaming coefficient loads that dominates a naive loop."""
    import triton as _triton
    import triton.language as _tl

    src = [
        f"@triton.jit",
        f"def _tvlpc_fwd_kernel_n{N}_k{K}(X, A, Y, T, S, HAS_STATE: tl.constexpr):",
    ]
    src.append("    b = tl.program_id(0)")
    src.append("    x_base = X + b * T")
    src.append(f"    a_base = A + b * T * {N}")
    src.append("    y_base = Y + b * T")
    src.append("    if HAS_STATE:")
    for i in range(N):
        src.append(f"        h{i} = tl.load(S + b * {N} + {i})")
    src.append("    else:")
    for i in range(N):
        src.append(f"        h{i} = tl.zeros([], dtype=X.dtype.element_ty)")
    src.append(f"    for t in range(0, T, {K}):")
    for s in range(K):
        for i in range(N):
            src.append(f"        a{s}_{i} = tl.load(a_base + (t + {s}) * {N} + {i})")
        src.append(f"        x{s} = tl.load(x_base + t + {s})")
    for s in range(K):
        terms = [f"a{s}_{i} * y{s - 1 - i}" for i in range(s)]
        terms += [f"a{s}_{i} * h{i - s}" for i in range(s, N)]
        src.append(f"        acc = {' + '.join(terms)}")
        src.append(f"        y{s} = x{s} - acc")
        src.append(f"        tl.store(y_base + t + {s}, y{s})")
    for i in range(N - 1, K - 1, -1):
        src.append(f"        h{i} = h{i - K}")
    for j in range(K - 1, -1, -1):
        src.append(f"        h{j} = y{K - 1 - j}")
    src.append("    if HAS_STATE:")
    for i in range(N):
        src.append(f"        tl.store(S + b * {N} + {i}, h{i})")

    body = "\n".join(src)
    filename = f"_tvlpc_fwd_kernel_n{N}_k{K}.py"
    linecache.cache[filename] = (len(body), None, body.splitlines(True), filename)
    ns = {}
    exec(
        compile("import triton\nimport triton.language as tl\n\n" + body, filename, "exec"),
        {"triton": _triton, "tl": _tl},
        ns,
    )
    return ns[f"_tvlpc_fwd_kernel_n{N}_k{K}"]


_UNROLL = 4
_KERNEL_CACHE = {}


def _get_kernel(N: int, K: int = _UNROLL):
    key = (N, K)
    k = _KERNEL_CACHE.get(key)
    if k is None:
        k = _make_lpc_kernel(N, K)
        _KERNEL_CACHE[key] = k
    return k


def lpc_forward(x: torch.Tensor, A: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
    """Time-varying all-pole filter. x: (B, T), A: (B, T, N), returns (B, T).

    state: optional contiguous (B, N) buffer holding the last N output samples
    of the previous block (filter history). It is seeded into the kernel at
    init and overwritten with this block's tail afterwards, so consecutive
    calls on adjacent chunks continue the same filter exactly. If None, the
    filter starts from zero state (bit-identical to a fresh filter)."""
    B, T, N = A.shape
    x = x.contiguous()
    A = A.contiguous()
    K = _UNROLL
    if state is not None:
        if state.shape != (B, N):
            raise ValueError(f"state must be ({B}, {N}), got {tuple(state.shape)}")
        state = state.contiguous()
        has_state = True
    else:
        has_state = False
    if T % K == 0:
        y = torch.empty_like(x)
        _get_kernel(N, K)[(B,)](x, A, y, T, state if has_state else x, has_state, num_warps=1)
        return y
    # Causal filter: zero-padding the tail is exact for the forward output,
    # then truncate. The padded region has A=0 so it would zero the kernel
    # history; recompute the true tail from the real samples instead.
    Tp = ((T + K - 1) // K) * K
    xp = F.pad(x, (0, Tp - T))
    Ap = F.pad(A, (0, 0, 0, Tp - T))
    y = torch.empty(B, Tp, device=x.device, dtype=x.dtype)
    _get_kernel(N, K)[(B,)](xp, Ap, y, Tp, state if has_state else xp, has_state, num_warps=1)
    if has_state:
        if T < N:
            raise ValueError(f"stateful lpc_forward needs T >= N, got T={T} N={N}")
        state.copy_(y[:, T - N : T].flip(1))
    return y[:, :T]


# ---------------------------------------------------------------------------
# autograd.Function: backward is itself a time-varying filter run in reverse
# (see torchlpc DAFx'24 derivation: grad_x_t = grad_y_t - sum_i A[t+i, i] *
# grad_x_{t+i}); grad_A = -outer(y_history, grad_x).
# ---------------------------------------------------------------------------
class TVLPC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        y = lpc_forward(x, A)
        ctx.save_for_backward(x.detach(), A.detach(), y.detach())
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, A, y = ctx.saved_tensors
        B, T, N = A.shape

        # Build the reversed/shifted coefficient matrix for the reverse pass.
        flipped_A = A.flip(2)
        padded_flipped_A = F.pad(flipped_A.transpose(1, 2), (0, N + 1))
        shifted_A = (
            padded_flipped_A.reshape(B, T + N + 1, N)[:, :-1, :]
            .reshape(B, N, T + N)
            .transpose(1, 2)
            .flip(2)
        )
        shifted_A = shifted_A[:, N:, :]

        # grad_x: filter grad_y backwards in time (zero initial condition).
        flipped_grad_x = lpc_forward(grad_y.flip(1), shifted_A.flip(1))
        grad_x = flipped_grad_x.flip(1)

        # grad_A = -outer(y_{t-1..t-N}, grad_x_t), via N shifted contiguous
        # multiplies (an unfold of this size is ~6ms; slices are ~free).
        padded_y = F.pad(y[:, :-1], (N, 0))
        grad_x_neg = -grad_x
        grad_A = torch.stack(
            [grad_x_neg * padded_y[:, N - 1 - i : N - 1 - i + T] for i in range(N)],
            dim=2,
        )

        return grad_x, grad_A


# ---------------------------------------------------------------------------
# Levinson-Durbin recursion (batched, differentiable): reflection/PARCOR
# coefficients k in (-1, 1)  ->  AR coefficients a (stable by construction).
# ---------------------------------------------------------------------------
def levinson_durbin(parcor: torch.Tensor) -> torch.Tensor:
    """parcor: (..., N) in (-1,1). Returns AR coefficients (..., N)."""
    N = parcor.shape[-1]
    a = torch.zeros_like(parcor)
    for i in range(1, N + 1):
        ki = parcor[..., i - 1 : i]
        new = a[..., :i].clone()
        if i > 1:
            rev = a[..., : i - 1].flip(-1)
            new[..., : i - 1] = a[..., : i - 1] + ki * rev
        new[..., i - 1] = ki[..., 0]
        a[..., :i] = new
    return a


# ---------------------------------------------------------------------------
# Fused Levinson-Durbin (forward + backward Triton kernels). The python loop
# above is launch-bound (~160 kernel launches, ~11ms fwd+bwd at training
# shape) which becomes prohibitive when the recursion must run per SAMPLE for
# the stability-preserving PARCOR interpolation. The fused version runs one
# program per (batch, block-of-T) lane with the order recursion in registers:
# forward computes the AR coefficients; backward runs the reverse recursion
# using the intermediate polynomials H saved during forward.
# ---------------------------------------------------------------------------
_LEVINSON_BLOCK = 64
_LEVINSON_CACHE = {}


def _make_levinson_kernels(N: int, BLOCK: int = _LEVINSON_BLOCK):
    import triton as _triton
    import triton.language as _tl

    hist = N * (N - 1) // 2  # total intermediate AR coefficients per (b, t)

    # ---------------- forward (saves intermediate polynomials) ----------------
    src = [f"@triton.jit", f"def _levinson_fwd_n{N}(K, A, Ht, T, SAVE_H: tl.constexpr, BLOCK: tl.constexpr):"]
    src.append("    b = tl.program_id(1)")
    src.append("    toff = tl.program_id(0) * BLOCK")
    src.append("    t = toff + tl.arange(0, BLOCK)")
    src.append("    mask = t < T")
    src.append(f"    base = b * T * {N} + t * {N}")
    src.append(f"    hbase = b * T * {hist} + t * {hist}")
    for i in range(N):
        src.append(f"    k{i} = tl.load(K + base + {i}, mask=mask, other=0.0)")
    for j in range(N):
        src.append(f"    a{j} = tl.zeros([BLOCK], dtype=K.dtype.element_ty)")
    for i in range(1, N + 1):
        for j in range(i - 1):
            src.append(f"    na{j} = a{j} + k{i-1} * a{i-2-j}")
        src.append(f"    na{i-1} = k{i-1}")
        for j in range(i):
            src.append(f"    a{j} = na{j}")
        if i < N:  # a^(N) is the output; only intermediates go to Ht (needed for backward)
            src.append("    if SAVE_H:")
            off = (i - 1) * i // 2
            for j in range(i):
                src.append(f"        tl.store(Ht + hbase + {off} + {j}, a{j}, mask=mask)")
    for j in range(N):
        src.append(f"    tl.store(A + base + {j}, a{j}, mask=mask)")

    fwd_src = "\n".join(src)
    fname = f"_levinson_fwd_n{N}.py"
    linecache.cache[fname] = (len(fwd_src), None, fwd_src.splitlines(True), fname)

    # ---------------- backward (reverse recursion) ----------------
    src = [f"@triton.jit", f"def _levinson_bwd_n{N}(K, Ht, GA, GK, T, BLOCK: tl.constexpr):"]
    src.append("    b = tl.program_id(1)")
    src.append("    toff = tl.program_id(0) * BLOCK")
    src.append("    t = toff + tl.arange(0, BLOCK)")
    src.append("    mask = t < T")
    src.append(f"    base = b * T * {N} + t * {N}")
    src.append(f"    hbase = b * T * {hist} + t * {hist}")
    for i in range(N):
        src.append(f"    k{i} = tl.load(K + base + {i}, mask=mask, other=0.0)")
    for j in range(N):
        src.append(f"    g{j} = tl.load(GA + base + {j}, mask=mask, other=0.0)")
    for j in range(N):
        src.append(f"    gk{j} = tl.zeros([BLOCK], dtype=K.dtype.element_ty)")
    for i in range(N, 0, -1):
        if i > 1:
            off = (i - 2) * (i - 1) // 2  # a^(i-1) has length i-1
            for j in range(i - 1):
                src.append(f"    a{j} = tl.load(Ht + hbase + {off} + {j}, mask=mask, other=0.0)")
        src.append(f"    gk{i-1} = g{i-1}")
        for j in range(i - 1):
            src.append(f"    gk{i-1} = gk{i-1} + g{j} * a{i-2-j}")
        if i > 1:
            for j in range(i - 1):
                src.append(f"    ng{j} = g{j} + g{i-2-j} * k{i-1}")
            for j in range(i - 1):
                src.append(f"    g{j} = ng{j}")
    for j in range(N):
        src.append(f"    tl.store(GK + base + {j}, gk{j}, mask=mask)")

    bwd_src = "\n".join(src)
    bname = f"_levinson_bwd_n{N}.py"
    linecache.cache[bname] = (len(bwd_src), None, bwd_src.splitlines(True), bname)

    ns_f = {}
    exec(compile("import triton\nimport triton.language as tl\n\n" + fwd_src, fname, "exec"), {"triton": _triton, "tl": _tl}, ns_f)
    ns_b = {}
    exec(compile("import triton\nimport triton.language as tl\n\n" + bwd_src, bname, "exec"), {"triton": _triton, "tl": _tl}, ns_b)
    return ns_f[f"_levinson_fwd_n{N}"], ns_b[f"_levinson_bwd_n{N}"]


def _get_levinson_kernels(N: int, BLOCK: int = _LEVINSON_BLOCK):
    key = (N, BLOCK)
    k = _LEVINSON_CACHE.get(key)
    if k is None:
        k = _make_levinson_kernels(N, BLOCK)
        _LEVINSON_CACHE[key] = k
    return k


class LevinsonFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k: torch.Tensor) -> torch.Tensor:
        """k: (B, T, N) PARCOR in (-1,1) -> (B, T, N) AR coefficients.

        The forward kernel writes the intermediate polynomials Ht (size
        B*T*N(N-1)/2) that backward replays. That buffer is pure overhead in
        no-grad inference (a 4-minute chunk would be ~3.7 GB at N=16), so Ht
        is only produced when a backward pass can actually be requested; in
        no-grad / inference the SAVE_H=False variant skips it entirely."""
        B, T, N = k.shape
        needs_grad = k.requires_grad
        k = k.contiguous()
        A = torch.empty_like(k)
        fwd, _ = _get_levinson_kernels(N)
        grid = (triton.cdiv(T, _LEVINSON_BLOCK), B)
        if needs_grad:
            H = torch.empty(B, T, N * (N - 1) // 2, device=k.device, dtype=k.dtype)
            fwd[grid](k, A, H, T, SAVE_H=True, BLOCK=_LEVINSON_BLOCK, num_warps=4)
            ctx.save_for_backward(k.detach(), H.detach())
        else:
            fwd[grid](k, A, A, T, SAVE_H=False, BLOCK=_LEVINSON_BLOCK, num_warps=4)
        return A

    @staticmethod
    def backward(ctx, grad_A: torch.Tensor):
        k, H = ctx.saved_tensors
        B, T, N = k.shape
        _, bwd = _get_levinson_kernels(N)
        GK = torch.empty_like(k)
        grid = (triton.cdiv(T, _LEVINSON_BLOCK), B)
        bwd[grid](k, H, grad_A.contiguous(), GK, T, BLOCK=_LEVINSON_BLOCK, num_warps=4)
        return GK


def levinson_durbin_fused(k: torch.Tensor) -> torch.Tensor:
    return LevinsonFused.apply(k)



