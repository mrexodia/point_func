#!/usr/bin/env python3
"""
Standalone 32/64-bit Point-Function Generator for MBA, DAG-walker, and SMT-hardness testing.

Modes:
  - buggy32      : 64-bit dual mixer with 32-bit rotations/shifts and 32-bit odd
                   multipliers, reproducing the half-word decoupling flaw
                   (S = lo+hi, D = lo-hi) and mod (2^33 + 1) closed-form solve.
  - hardened     : 64-bit dual mixer with strictly odd non-complementary rotations
                   in [7..57] on subtraction (gcd(2^r - 1, 2^64 - 1) = 1),
                   mid-range odd right shifts in [19..37] on addition (0 bits of
                   modular fold invariant), and balanced 64-bit odd multipliers.
  - xorshift32   : Unrolled 32-bit Marsaglia xorshift32 SSA diamond DAG
                   (default 21 rounds = 63 chained BvXor stages -> 2^63 tree paths
                   from ~130 DAG nodes), reproducing the exact diamond-DAG pattern
                   that causes exponential blowup in unmemoized AST/DAG walkers
                   and plain CDCL bit-blasters (note: GF(2)-linear, so solvable by
                   Gaussian elimination).
  - xorshift-arx : 64-bit unrolled xorshift diamond DAG interleaved with balanced
                   64-bit odd-multiplier ARX steps across two feed-forward XORed
                   branches F(x) ^ G(x), combining 2^(3R) tree-vs-DAG blowup with
                   non-linear GF(2) + Z/2^64 carry mixing (breaks GF(2) Gaussian
                   elimination, Hensel T-function lifting, and step-by-step
                   backward inversion).
  - pcg-rxs      : 64-bit dual-branch data-dependent-shift point function based on
                   PCG-RXS-M-XS: ((s ^ ((s >> 32) >> (s >> 60))) * M2) ^ ...,
                   forcing 16-way barrel-shifter bit-blasting coupled to 64x64
                   multipliers and feeding MSBs (bits 60..63) into low/mid bits.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1

# Full-period Marsaglia (2003) 32-bit xorshift triples (a, b, c):
# s ^= s << a; s ^= s >> b; s ^= s << c
XORSHIFT32_TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (13, 17, 5),
    (11, 21, 13),
    (7, 9, 8),
    (6, 21, 7),
    (5, 17, 13),
    (9, 21, 11),
    (15, 19, 3),
    (3, 23, 11),
)

# Full-period Marsaglia (2003) 64-bit xorshift triples (a, b, c):
XORSHIFT64_TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (13, 7, 17),
    (12, 25, 27),
    (7, 9, 8),
    (11, 29, 14),
    (9, 21, 5),
    (17, 23, 13),
)


def rol64(v: int, r: int) -> int:
    r &= 63
    return ((v << r) | (v >> (64 - r))) & M64


def ror64(v: int, r: int) -> int:
    r &= 63
    return ((v >> r) | (v << (64 - r))) & M64


def shr64(v: int, r: int) -> int:
    return (v & M64) >> r


def _apply_mix_op(v: int, op: str, r: int) -> int:
    if op == "rol":
        return rol64(v, r)
    if op == "ror":
        return ror64(v, r)
    if op == "shr":
        return shr64(v, r)
    raise ValueError(f"unknown op: {op}")


def _fmt_mix_op(expr: str, op: str, r: int) -> str:
    if op == "rol":
        return f"rol64({expr}, {r})"
    if op == "ror":
        return f"ror64({expr}, {r})"
    if op == "shr":
        return f"({expr} >> {r})"
    raise ValueError(f"unknown op: {op}")


def _rand_odd(rng: random.Random, bits: int) -> int:
    return (rng.getrandbits(bits) | 1) & ((1 << bits) - 1)


def _rand_hardened_mul64(rng: random.Random) -> int:
    """Full-width 64-bit odd multiplier with balanced Hamming weight."""
    while True:
        c = rng.getrandbits(64) | 1 | (1 << 63)
        if 24 <= bin(c).count("1") <= 40:
            return c


def _rand_nonzero64(rng: random.Random) -> int:
    while True:
        c = rng.getrandbits(64)
        if 20 <= bin(c).count("1") <= 44:
            return c


def _rand_nonzero32(rng: random.Random) -> int:
    while True:
        c = rng.getrandbits(32)
        if 10 <= bin(c).count("1") <= 22:
            return c


@dataclass
class BranchSpec:
    # Left mixer:  p1 = (x - op1(x, r1)) * c1 ; f = p1 - op2(p1, r2)
    # Right mixer: p2 = (x + op3(x, r3)) * c2 ; g = p2 + op4(p2, r4)
    # Output:      f ^ g
    op1: str
    r1: int
    c1: int
    op2: str
    r2: int
    op3: str
    r3: int
    c2: int
    op4: str
    r4: int

    def eval(self, x: int) -> int:
        x &= M64
        d = (x - _apply_mix_op(x, self.op1, self.r1)) & M64
        p1 = (d * self.c1) & M64
        f = (p1 - _apply_mix_op(p1, self.op2, self.r2)) & M64

        s = (x + _apply_mix_op(x, self.op3, self.r3)) & M64
        p2 = (s * self.c2) & M64
        g = (p2 + _apply_mix_op(p2, self.op4, self.r4)) & M64
        return (f ^ g) & M64

    def to_c(self, var: str = "x") -> str:
        d = f"({var} - {_fmt_mix_op(var, self.op1, self.r1)})"
        p1 = f"({d} * {self.c1:#x}ULL)"
        f = f"({p1} - {_fmt_mix_op(p1, self.op2, self.r2)})"

        s = f"({var} + {_fmt_mix_op(var, self.op3, self.r3)})"
        p2 = f"({s} * {self.c2:#x}ULL)"
        g = f"({p2} + {_fmt_mix_op(p2, self.op4, self.r4)})"
        return f"({f} ^ {g})"


@dataclass
class Xorshift32UnrolledSpec:
    """
    Unrolled 32-bit xorshift diamond DAG + narrow post-projection check,
    modeled directly after the 13..21-round xorshift32 queries that create
    63+ chained BvXor diamond stages (2^(3*rounds) tree paths from O(rounds)
    SSA/DAG nodes).

    Optional pre_xor whitens x=0 so x=0 is not a fixed point of the linear
    xorshift core.
    """
    triple: Tuple[int, int, int]
    rounds: int
    pre_xor: int

    def eval(self, x: int) -> int:
        a, b, c = self.triple
        s = (x ^ self.pre_xor) & M32
        for _ in range(self.rounds):
            s = (s ^ ((s << a) & M32)) & M32
            s = (s ^ (s >> b)) & M32
            s = (s ^ ((s << c) & M32)) & M32
        return s

    def emit_c_helper(self, fn_name: str) -> str:
        a, b, c = self.triple
        lines = [
            f"static inline uint32_t {fn_name}(uint32_t x) {{",
            f"    uint32_t s = x ^ {self.pre_xor:#010x}U;",
        ]
        for r in range(self.rounds):
            lines.append(
                f"    s ^= s << {a}; s ^= s >> {b}; s ^= s << {c}; // round {r + 1}/{self.rounds}"
            )
        lines.append("    return s;")
        lines.append("}")
        return "\n".join(lines)


@dataclass
class XorshiftArxBranch:
    """
    Single 64-bit unrolled xorshift + odd-multiplier ARX branch:
      s = x ^ pre_xor
      repeat R times:
        s ^= s << a; s ^= s >> b; s ^= s << c   (3-stage diamond DAG)
        s = (s + add_k) * mul_k                 (non-linear carry + ring mix)
    Two independent branches F(x) ^ G(x) are XORed per check to prevent
    step-by-step backward inversion while retaining 2^(3R) diamond-DAG paths.
    """
    triple: Tuple[int, int, int]
    pre_xor: int
    round_keys: List[Tuple[int, int]]  # [(add_k, mul_k), ...]

    def eval(self, x: int) -> int:
        a, b, c = self.triple
        s = (x ^ self.pre_xor) & M64
        for add_k, mul_k in self.round_keys:
            s = (s ^ ((s << a) & M64)) & M64
            s = (s ^ (s >> b)) & M64
            s = (s ^ ((s << c) & M64)) & M64
            s = (((s + add_k) & M64) * mul_k) & M64
        return s

    def emit_c_steps(self, var_name: str, input_var: str = "x") -> List[str]:
        a, b, c = self.triple
        lines = [f"    uint64_t {var_name} = {input_var} ^ {self.pre_xor:#018x}ULL;"]
        for idx, (add_k, mul_k) in enumerate(self.round_keys, start=1):
            lines.append(
                f"    {var_name} ^= {var_name} << {a}; "
                f"{var_name} ^= {var_name} >> {b}; "
                f"{var_name} ^= {var_name} << {c};"
            )
            lines.append(
                f"    {var_name} = ({var_name} + {add_k:#018x}ULL) * {mul_k:#018x}ULL; // round {idx}"
            )
        return lines


@dataclass
class XorshiftArxPairSpec:
    left: XorshiftArxBranch
    right: XorshiftArxBranch

    def eval(self, x: int) -> int:
        return (self.left.eval(x) ^ self.right.eval(x)) & M64

    def emit_c_helper(self, fn_name: str) -> str:
        lines = [f"static inline uint64_t {fn_name}(uint64_t x) {{"]
        lines.extend(self.left.emit_c_steps("f", "x"))
        lines.extend(self.right.emit_c_steps("g", "x"))
        lines.append("    return f ^ g;")
        lines.append("}")
        return "\n".join(lines)


@dataclass
class PcgRxsBranch:
    """
    64-bit PCG-RXS-M-XS data-dependent-shift permutation branch:
      s = (x ^ k_pre) * m1
      u = (((s >> 32) >> (s >> 60)) ^ s) * m2
      out = u ^ (u >> r_out)
    Generalizes the irreducible data-dependent-shift point function structure
    with independent full-width constants (k_pre, m1, m2) per branch/round.
    """
    k_pre: int
    m1: int
    m2: int
    r_out: int

    def eval(self, x: int) -> int:
        s = ((x ^ self.k_pre) * self.m1) & M64
        var_shift = (s >> 60) & 0xF
        u = ((((s >> 32) >> var_shift) ^ s) * self.m2) & M64
        return (u ^ (u >> self.r_out)) & M64

    def to_c_inline(self, expr: str) -> str:
        s = f"(({expr} ^ {self.k_pre:#018x}ULL) * {self.m1:#018x}ULL)"
        u = f"(((({s} >> 32) >> ({s} >> 60)) ^ {s}) * {self.m2:#018x}ULL)"
        return f"({u} ^ ({u} >> {self.r_out}))"


@dataclass
class PcgRxsPairSpec:
    left_rounds: List[PcgRxsBranch]
    right_rounds: List[PcgRxsBranch]

    def eval(self, x: int) -> int:
        fl = x & M64
        for br in self.left_rounds:
            fl = br.eval(fl)
        gr = x & M64
        for br in self.right_rounds:
            gr = br.eval(gr)
        return (fl ^ gr) & M64

    def to_c_inline(self, var: str = "x") -> str:
        fl = var
        for br in self.left_rounds:
            fl = br.to_c_inline(fl)
        gr = var
        for br in self.right_rounds:
            gr = br.to_c_inline(gr)
        return f"({fl} ^ {gr})"

    def emit_c_helper(self, fn_name: str) -> str:
        lines = [
            f"static inline uint64_t {fn_name}(uint64_t x) {{",
            "    uint64_t f = x, g = x;",
        ]
        for idx, br in enumerate(self.left_rounds, start=1):
            lines.append(f"    {{ uint64_t s = (f ^ {br.k_pre:#018x}ULL) * {br.m1:#018x}ULL;")
            lines.append(f"      uint64_t u = (((s >> 32) >> (s >> 60)) ^ s) * {br.m2:#018x}ULL;")
            lines.append(f"      f = u ^ (u >> {br.r_out}); }} // left round {idx}")
        for idx, br in enumerate(self.right_rounds, start=1):
            lines.append(f"    {{ uint64_t s = (g ^ {br.k_pre:#018x}ULL) * {br.m1:#018x}ULL;")
            lines.append(f"      uint64_t u = (((s >> 32) >> (s >> 60)) ^ s) * {br.m2:#018x}ULL;")
            lines.append(f"      g = u ^ (u >> {br.r_out}); }} // right round {idx}")
        lines.append("    return f ^ g;")
        lines.append("}")
        return "\n".join(lines)


def make_branch_buggy32(rng: random.Random, force_decoupled: bool = False) -> BranchSpec:
    """Reproduces the 32-bit rotation/shift structure with the half-word flaw."""
    op1 = rng.choice(["rol", "ror"]) if force_decoupled else rng.choice(["rol", "ror", "shr"])
    op2 = rng.choice(["rol", "ror"]) if force_decoupled else rng.choice(["rol", "ror", "shr"])
    op3 = rng.choice(["rol", "ror"])
    op4 = "shr" if force_decoupled else rng.choice(["rol", "ror", "shr"])
    return BranchSpec(
        op1=op1, r1=32, c1=_rand_odd(rng, 32), op2=op2, r2=32,
        op3=op3, r3=32, c2=_rand_odd(rng, 32), op4=op4, r4=32,
    )


def make_branch_hardened(rng: random.Random) -> BranchSpec:
    """
    Fully hardened mixer branch (0.000 bits of modular fold invariant):
      - Subtraction mixer uses strictly odd rotations in [7..57] (or mid-range
        odd right shifts in [19..37]), so gcd(2^r - 1, 2^64 - 1) == 1 (zero
        fold leak on v - op(v, r) and no power-of-2 limb boundaries).
      - Addition mixer uses mid-range odd right shifts in [19..37] instead of
        cyclic rotations, closing the mod-3 fold invariant of v + rot(v, r)
        (since 2^odd + 1 is always divisible by 3, whereas v + (v >> r) has
        zero modular fold invariant).
      - Pairwise non-complementary shift/rotation magnitudes
        (min(r_i, 64 - r_i) all distinct) so no two operations alias.
      - Balanced full-width 64-bit odd multipliers (bit 63 set, popcount 24..40).
    """
    mid_odd_shifts = list(range(19, 38, 2))  # 19, 21, ..., 37
    r3 = rng.choice(mid_odd_shifts)
    used_mags = {min(r3, 64 - r3)}
    r4 = rng.choice([r for r in mid_odd_shifts if min(r, 64 - r) not in used_mags])
    used_mags.add(min(r4, 64 - r4))

    op2 = rng.choice(["rol", "ror", "shr"])
    if op2 == "shr":
        r2 = rng.choice([r for r in mid_odd_shifts if min(r, 64 - r) not in used_mags])
    else:
        m2 = rng.choice([m for m in range(7, 32, 2) if m not in used_mags])
        r2 = m2 if rng.getrandbits(1) else 64 - m2
    used_mags.add(min(r2, 64 - r2))

    m1 = rng.choice([m for m in range(7, 32, 2) if m not in used_mags])
    r1 = m1 if rng.getrandbits(1) else 64 - m1

    return BranchSpec(
        op1=rng.choice(["rol", "ror"]), r1=r1, c1=_rand_hardened_mul64(rng),
        op2=op2, r2=r2,
        op3="shr", r3=r3, c2=_rand_hardened_mul64(rng),
        op4="shr", r4=r4,
    )


def make_xorshift32_unrolled(
    rng: random.Random,
    rounds: int,
    triple_index: Optional[int] = None,
) -> Xorshift32UnrolledSpec:
    if triple_index is not None:
        triple = XORSHIFT32_TRIPLES[triple_index % len(XORSHIFT32_TRIPLES)]
    else:
        triple = rng.choice(XORSHIFT32_TRIPLES)
    return Xorshift32UnrolledSpec(
        triple=triple,
        rounds=rounds,
        pre_xor=_rand_nonzero32(rng),
    )


def make_xorshift_arx_pair(rng: random.Random, rounds: int) -> XorshiftArxPairSpec:
    t_left = rng.choice(XORSHIFT64_TRIPLES)
    t_right = rng.choice([t for t in XORSHIFT64_TRIPLES if t != t_left])
    left = XorshiftArxBranch(
        triple=t_left,
        pre_xor=_rand_nonzero64(rng),
        round_keys=[(_rand_nonzero64(rng), _rand_hardened_mul64(rng)) for _ in range(rounds)],
    )
    right = XorshiftArxBranch(
        triple=t_right,
        pre_xor=_rand_nonzero64(rng),
        round_keys=[(_rand_nonzero64(rng), _rand_hardened_mul64(rng)) for _ in range(rounds)],
    )
    return XorshiftArxPairSpec(left=left, right=right)


def make_pcg_rxs_pair(rng: random.Random, rounds: int) -> PcgRxsPairSpec:
    out_shifts = [27, 29, 31, 33]
    left_rounds = [
        PcgRxsBranch(
            k_pre=_rand_nonzero64(rng),
            m1=_rand_hardened_mul64(rng),
            m2=_rand_hardened_mul64(rng),
            r_out=rng.choice(out_shifts),
        )
        for _ in range(rounds)
    ]
    right_rounds = [
        PcgRxsBranch(
            k_pre=_rand_nonzero64(rng),
            m1=_rand_hardened_mul64(rng),
            m2=_rand_hardened_mul64(rng),
            r_out=rng.choice(out_shifts),
        )
        for _ in range(rounds)
    ]
    return PcgRxsPairSpec(left_rounds=left_rounds, right_rounds=right_rounds)


def default_rounds_for_mode(mode: str) -> int:
    if mode == "xorshift32":
        return 21  # 21 rounds = 63 chained BvXor diamond stages (matches live solver hang)
    if mode == "xorshift-arx":
        return 6   # 18 xorshift stages + 6 64-bit multiplies per branch
    return 1


def generate_point_function(
    target_x: int,
    mode: str = "hardened",
    num_checks: int = 2,
    rounds: Optional[int] = None,
    seed: Optional[int] = None,
    inline_pcg: bool = True,
) -> Tuple[str, int]:
    if num_checks < 1:
        raise ValueError("num_checks must be >= 1")
    eff_rounds = default_rounds_for_mode(mode) if rounds is None else rounds
    if eff_rounds < 1:
        raise ValueError("rounds must be >= 1")

    rng = random.Random(seed)
    is_32bit = mode == "xorshift32"
    mask = M32 if is_32bit else M64
    c_type = "uint32_t" if is_32bit else "uint64_t"
    lit_suffix = "U" if is_32bit else "ULL"
    hex_width = 10 if is_32bit else 18
    target_x &= mask

    helpers: List[str] = []
    checks: List[Tuple[Callable[[int], int], str, int]] = []

    if mode in ("buggy32", "hardened"):
        def make_chain(force_decoupled: bool = False) -> Tuple[Callable[[int], int], Callable[[str], str]]:
            specs = [
                make_branch_buggy32(rng, force_decoupled=force_decoupled)
                if mode == "buggy32"
                else make_branch_hardened(rng)
                for _ in range(eff_rounds)
            ]

            def eval_fn(x: int) -> int:
                v = x & M64
                for sp in specs:
                    v = sp.eval(v)
                return v

            def c_fn(var: str = "x") -> str:
                expr = var
                for sp in specs:
                    expr = sp.to_c(expr)
                return expr

            return eval_fn, c_fn

        for i in range(num_checks):
            ev, to_c = make_chain(force_decoupled=(mode == "buggy32" and i == 0))
            expected = ev(target_x)
            checks.append((ev, to_c("x"), expected))
        mag_ev, mag_to_c_fn = make_chain(force_decoupled=False)
        mag_expr = mag_to_c_fn("x")
        mag_val = mag_ev(target_x)

    elif mode == "xorshift32":
        # Check 0 uses classic Marsaglia (13, 17, 5); additional checks use distinct triples.
        for i in range(num_checks):
            sp = make_xorshift32_unrolled(rng, rounds=eff_rounds, triple_index=i)
            fn_name = f"xorshift32_check_{i}"
            helpers.append(sp.emit_c_helper(fn_name))
            checks.append((sp.eval, f"{fn_name}(x)", sp.eval(target_x)))
        mag_sp = make_xorshift32_unrolled(rng, rounds=eff_rounds, triple_index=num_checks)
        helpers.append(mag_sp.emit_c_helper("xorshift32_magic"))
        mag_expr = "xorshift32_magic(x)"
        mag_val = mag_sp.eval(target_x)

    elif mode == "xorshift-arx":
        for i in range(num_checks):
            sp = make_xorshift_arx_pair(rng, rounds=eff_rounds)
            fn_name = f"xorshift_arx_check_{i}"
            helpers.append(sp.emit_c_helper(fn_name))
            checks.append((sp.eval, f"{fn_name}(x)", sp.eval(target_x)))
        mag_sp = make_xorshift_arx_pair(rng, rounds=eff_rounds)
        helpers.append(mag_sp.emit_c_helper("xorshift_arx_magic"))
        mag_expr = "xorshift_arx_magic(x)"
        mag_val = mag_sp.eval(target_x)

    elif mode == "pcg-rxs":
        use_inline = inline_pcg and eff_rounds == 1
        for i in range(num_checks):
            sp = make_pcg_rxs_pair(rng, rounds=eff_rounds)
            if use_inline:
                expr_c = sp.to_c_inline("x")
            else:
                fn_name = f"pcg_rxs_check_{i}"
                helpers.append(sp.emit_c_helper(fn_name))
                expr_c = f"{fn_name}(x)"
            checks.append((sp.eval, expr_c, sp.eval(target_x)))
        mag_sp = make_pcg_rxs_pair(rng, rounds=eff_rounds)
        if use_inline:
            mag_expr = mag_sp.to_c_inline("x")
        else:
            helpers.append(mag_sp.emit_c_helper("pcg_rxs_magic"))
            mag_expr = "pcg_rxs_magic(x)"
        mag_val = mag_sp.eval(target_x)

    else:
        raise ValueError(f"unknown mode: {mode}")

    # Self-verify on target_x and 64 random non-target inputs
    cond_target = 0
    for ev, _, expected in checks:
        cond_target |= (ev(target_x) - expected) & mask
    assert cond_target == 0, "target_x did not satisfy generated point function!"

    for _ in range(64):
        rx = rng.getrandbits(32 if is_32bit else 64)
        if rx == target_x:
            continue
        c = 0
        for ev, _, expected in checks:
            c |= (ev(rx) - expected) & mask
        # Note: a single 32-bit bijective xorshift32 check has 0 collisions on 32-bit inputs!
        assert c != 0, "unexpected collision on random input!"

    cond_expr = " | ".join(
        f"({expr} - {expected:#0{hex_width}x}{lit_suffix})" for _, expr, expected in checks
    )

    preamble_parts = ["#include <stdint.h>"]
    if mode in ("buggy32", "hardened"):
        preamble_parts.append(
            "static inline uint64_t rol64(uint64_t v, unsigned r) { return (v << (r & 63)) | (v >> ((64 - r) & 63)); }\n"
            "static inline uint64_t ror64(uint64_t v, unsigned r) { return (v >> (r & 63)) | (v << ((64 - r) & 63)); }"
        )
    if helpers:
        preamble_parts.extend(helpers)
    preamble = "\n\n".join(preamble_parts)

    c_code = f"""{preamble}

// mode={mode}, rounds={eff_rounds}, target x={target_x:#0{hex_width}x} ({target_x}), magicalconstant(x)={mag_val:#0{hex_width}x}
int check_and_derive({c_type} x, {c_type} *out_magic) {{
    if ({cond_expr}) {{
        {c_type} magicalconstant = {mag_expr};
        if (out_magic) *out_magic = magicalconstant;
        return 1; // x != target_x branch
    }} else {{
        if (out_magic) *out_magic = 0{lit_suffix};
        return 0; // ONLY reached when x == {target_x:#0{hex_width}x}
    }}
}}
"""
    return c_code, mag_val


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate 32/64-bit DAG-heavy and SMT-hard point functions."
    )
    ap.add_argument(
        "--target",
        type=lambda s: int(s, 0),
        default=67676767,
        help="Secret target x (decimal or 0x... hex; masked to 32 bits in xorshift32 mode; default: 67676767)",
    )
    ap.add_argument(
        "--mode",
        choices=["buggy32", "hardened", "xorshift32", "xorshift-arx", "pcg-rxs"],
        default="hardened",
        help=(
            "buggy32 (32-bit rotate flaw), hardened (64-bit odd-shift/rot dual mixer), "
            "xorshift32 (unrolled 32-bit Marsaglia diamond DAG), "
            "xorshift-arx (64-bit unrolled xorshift diamond DAG + odd-mul ARX), "
            "or pcg-rxs (64-bit data-dependent-shift PCG-RXS-M-XS dual mixer)"
        ),
    )
    ap.add_argument("--checks", type=int, default=2, help="Number of OR-ed hash checks (default: 2)")
    ap.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Rounds per check (default: 21 for xorshift32, 6 for xorshift-arx, 1 for other modes)",
    )
    ap.add_argument("--seed", type=int, default=None, help="Optional PRNG seed for reproducibility")
    ap.add_argument(
        "--no-inline-pcg",
        action="store_true",
        help="Emit static inline C helpers instead of a single inline expression in 1-round pcg-rxs mode",
    )
    args = ap.parse_args()

    c_code, _ = generate_point_function(
        target_x=args.target,
        mode=args.mode,
        num_checks=args.checks,
        rounds=args.rounds,
        seed=args.seed,
        inline_pcg=not args.no_inline_pcg,
    )
    print(c_code)


if __name__ == "__main__":
    main()
