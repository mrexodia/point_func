#!/usr/bin/env python3
"""
Standalone 64-bit Point-Function Generator for MBA / SMT-hardness testing.

Modes:
  - buggy32  : Uses 32-bit rotations/shifts (rol/ror/shr 32) and 32-bit odd
               multipliers, reproducing the half-word decoupling flaw
               (S = lo+hi, D = lo-hi, lo32(p - rol32(p)) + hi32(...) in {0, -1})
               and the mod (2^33 + 1) closed-form inversion of D.
  - hardened : Uses strictly odd, non-complementary rotations in [7..57] on the
               subtraction mixer (gcd(2^r - 1, 2^64 - 1) = 1, zero fold leak),
               mid-range odd right shifts in [19..37] on the addition mixer
               (closing the mod-3 leak of v + rot(v, r) since 3 | 2^odd + 1),
               and balanced full 64-bit odd multipliers across f(x) ^ g(x).
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

M64 = (1 << 64) - 1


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


def _rand_odd(rng: random.Random, bits: int) -> int:
    return (rng.getrandbits(bits) | 1) & ((1 << bits) - 1)


def _rand_hardened_mul64(rng: random.Random) -> int:
    """Full-width 64-bit odd multiplier with balanced Hamming weight."""
    while True:
        c = rng.getrandbits(64) | 1 | (1 << 63)
        if 24 <= bin(c).count("1") <= 40:
            return c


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
    # Pick r3, r4 for the addition mixer (shr) with distinct canonical magnitudes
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


def generate_point_function(
    target_x: int,
    mode: str = "hardened",
    num_checks: int = 2,
    rounds: int = 1,
    seed: Optional[int] = None,
) -> Tuple[str, int]:
    rng = random.Random(seed)
    target_x &= M64

    def make_chain(force_decoupled: bool = False) -> Tuple[Callable[[int], int], Callable[[str], str]]:
        specs = [
            make_branch_buggy32(rng, force_decoupled=force_decoupled)
            if mode == "buggy32"
            else make_branch_hardened(rng)
            for _ in range(rounds)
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

    checks: List[Tuple[Callable[[int], int], str, int]] = []
    for i in range(num_checks):
        ev, to_c = make_chain(force_decoupled=(mode == "buggy32" and i == 0))
        expected = ev(target_x)
        checks.append((ev, to_c("x"), expected))

    mag_ev, mag_to_c = make_chain(force_decoupled=False)
    mag_val = mag_ev(target_x)

    # Self-verify on target_x and 64 random non-target inputs
    cond_target = 0
    for ev, _, expected in checks:
        cond_target |= (ev(target_x) - expected) & M64
    assert cond_target == 0, "target_x did not satisfy generated point function!"

    for _ in range(64):
        rx = rng.getrandbits(64)
        if rx == target_x:
            continue
        c = 0
        for ev, _, expected in checks:
            c |= (ev(rx) - expected) & M64
        assert c != 0, "unexpected collision on random input!"

    cond_expr = " | ".join(f"({expr} - {expected:#018x}ULL)" for _, expr, expected in checks)
    c_code = f"""#include <stdint.h>

static inline uint64_t rol64(uint64_t v, unsigned r) {{ return (v << (r & 63)) | (v >> ((64 - r) & 63)); }}
static inline uint64_t ror64(uint64_t v, unsigned r) {{ return (v >> (r & 63)) | (v << ((64 - r) & 63)); }}

// mode={mode}, target x={target_x:#018x} ({target_x}), magicalconstant(x)={mag_val:#018x}
int check_and_derive(uint64_t x, uint64_t *out_magic) {{
    if ({cond_expr}) {{
        uint64_t magicalconstant = {mag_to_c("x")};
        if (out_magic) *out_magic = magicalconstant;
        return 1; // x != target_x branch
    }} else {{
        if (out_magic) *out_magic = 0ULL;
        return 0; // ONLY reached when x == {target_x:#018x}
    }}
}}
"""
    return c_code, mag_val


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate 64-bit SMT-hard point functions (buggy32 vs hardened)."
    )
    ap.add_argument(
        "--target",
        type=lambda s: int(s, 0),
        default=67676767,
        help="64-bit secret target x (decimal or 0x... hex; default: 67676767)",
    )
    ap.add_argument(
        "--mode",
        choices=["buggy32", "hardened"],
        default="hardened",
        help="buggy32 reproduces the 32-bit rotation decoupling flaw; hardened avoids it",
    )
    ap.add_argument("--checks", type=int, default=2, help="Number of OR-ed hash checks (default: 2)")
    ap.add_argument("--rounds", type=int, default=1, help="Mixer rounds per check (default: 1; use 2 for extra margin)")
    ap.add_argument("--seed", type=int, default=None, help="Optional PRNG seed for reproducibility")
    args = ap.parse_args()

    c_code, _ = generate_point_function(
        target_x=args.target,
        mode=args.mode,
        num_checks=args.checks,
        rounds=args.rounds,
        seed=args.seed,
    )
    print(c_code)


if __name__ == "__main__":
    main()
