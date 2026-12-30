# 32/64-Bit Point-Function Generator (`point_func_gen.py`)

A standalone Python 3 generator for **SMT-hard and DAG-stressing point functions** with data-flow-bound constants. It includes five construction modes spanning algebraic decoupling bugs, hardened modular/GF(2) mixers, unrolled `xorshift` diamond DAGs, and data-dependent-shift constructions.

## Modes Overview

| Mode | Width | Default `--rounds` | Core Structure | Primary Target / Property |
|---|---:|---:|---|---|
| `buggy32` | 64-bit | `1` | Dual `f(x) ^ g(x)` with `rol/ror/shr 32` + 32-bit odd multipliers | Reproduces the half-word decoupling flaw ($2^{64} \to 2^{32}$ scan + $O(1)$ $\bmod (2^{33}+1)$ closed-form solve) |
| `hardened` | 64-bit | `1` | Dual `f(x) ^ g(x)` with odd rotations `[7..57]` on `-`, mid-range odd `>>` `[19..37]` on `+`, balanced 64-bit odd multipliers | Zero modular fold invariants (`0.000` bits leaked), resists bit-blasting SMT and MBA simplifiers |
| `xorshift32` | 32-bit | `21` | Unrolled Marsaglia `xorshift32` SSA chain (`s ^= s << a; s ^= s >> b; s ^= s << c`) | **Diamond-DAG / tree-unfolding stress:** `21` rounds = `63` chained `^` stages (`~130` DAG nodes $\to 2^{63}$ tree paths); stalls unmemoized AST/DAG walkers and plain DPLL/CDCL bit-blasters, **but is GF(2)-linear** (solvable in $<1\text{ ms}$ via GF(2) Gaussian elimination) |
| `xorshift-arx` | 64-bit | `6` | Unrolled 64-bit `xorshift` diamond DAG interleaved with `s = (s + A_r) * M_r` across dual feed-forward `F(x) ^ G(x)` branches | **Diamond-DAG + non-linear ARX/mul:** keeps $2^{3R}$ diamond-DAG sharing while breaking GF(2) Gaussian elimination (via `+`/`*`), Hensel T-function lifting (via `>> b`), and backward step inversion (via `F(x) ^ G(x)`) |
| `pcg-rxs` | 64-bit | `1` | Dual-branch `PCG-RXS-M-XS` data-dependent shift: `(((s >> 32) >> (s >> 60)) ^ s) * M2` with `s = (x ^ K) * M1` | **Variable-shift barrel-MUX + 64x64 multiplier coupling:** feeds MSBs (`s >> 60`) into variable shift amounts between 64-bit multiplications; irreducible to linear/polynomial MBA passes |

---

## What This Construction Does

Given a secret target `x*`, the generator emits a C guard of the form:

```c
if ((H1(x) - C1) | (H2(x) - C2)) {
    uint64_t magicalconstant = H3(x);
    ...
} else {
    // ONLY reached when x == x*
}
```

### Practical Obfuscation Uses
- **Anti-symbolic-execution / anti-SMT guards:** Prevents symbolic executors and bit-blasting SMT solvers from synthesizing the trigger input `x*`.
- **Anti-patching via data-flow binding:** Deriving `magicalconstant = H3(x)` inside the guarded block binds downstream computation (key material, jump-table indices, MBA constants) to `x` so flipping `JNZ -> JZ` fails unless `x*` is known.
- **Solver & deobfuscator torture testing:** Exercises exponential tree-vs-DAG blowups (`xorshift32`, `xorshift-arx`), barrel-shifter + multiplier coupling (`pcg-rxs`), and modular fold-invariant attacks (`buggy32` vs. `hardened`).

---

## Algebraic & Solver Analysis by Mode

### 1. `buggy32` vs. `hardened`
When all rotations/shifts are `32` (`rol64(x, 32) == ror64(x, 32)` swaps `(hi, lo)`):
1. Let `S = (lo + hi) mod 2^32` (carry `c_s in {0, 1}`) and `D = (lo - hi) mod 2^32` (borrow `b_d in {0, 1}`).
2. `x + rol64(x, 32)` depends **only on `(S, c_s)`**, and `x - rol64(x, 32)` depends **only on `(D, b_d)`**, decoupling `Hi(x) = F(D, b_d) ^ G(S, c_s)`.
3. For any 64-bit `p1`, `F = p1 - rol64(p1, 32)` satisfies `lo32(F) + hi32(F) in {0, 0xffffffff}`. Testing `F = C ^ G(S, c_s)` eliminates `D` completely ($2^{32} \times 2$ scan in ~3s or CaDiCaL SAT in ~9s).
4. With `(S, c_s)` fixed and `c1 < 2^32`, `2 * c1 * D = V (mod 2^33 + 1)` recovers `D` in **closed form in $O(1)$**.

More generally, `p - rot(p, r)` leaks a `mod (2^gcd(r, 64) - 1)` fold invariant whenever `r` is even, and `p + rot(p, r)` **always** leaks a `mod 3` fold invariant because `3 | (2^r + 1)` for odd `r` (and `gcd(2^r + 1, 2^64 - 1) >= 3` for even `r < 64`). `hardened` closes both by pairing odd rotations `[7..57]` on subtraction with mid-range odd right shifts `>>` `[19..37]` on addition and full-width 64-bit odd multipliers.

### 2. `xorshift32` vs. `xorshift-arx`
In unrolled `xorshift32` (`s ^= s << 13; s ^= s >> 17; s ^= s << 5` repeated `R = 21` times):
- **Why it breaks naive frontends and plain CDCL:** Each `s_next = (s << k) ^ s` references `s` **twice**. Across `21` rounds (`63` XOR stages), the SSA/wire representation has only `~130` DAG nodes, **but $2^{63} \approx 9.22 \times 10^{18}$ tree paths** (or Fibonacci $F(64) \approx 1.06 \times 10^{13}$ paths under a depth-64 cutoff). Any solver pass, constant/bit-mask analyzer, or simplifier that walks the expression without DAG memoization hangs indefinitely in $O(\text{depth})$ memory.
- **Why pure `xorshift32` is NOT hard for GF(2) solvers:** Every shift-XOR step is a linear matrix over $\text{GF}(2)^{32}$, so $H(x) = M^R (x \oplus K_0)$ inverts in microseconds via $32 \times 32$ $\text{GF}(2)$ Gaussian elimination (e.g., CryptoMiniSat or Z3's XOR tactic).
- **How `xorshift-arx` hardens it:** Interleaving `s = (s + A_r) * M_r` after each 3-step `xorshift64` block destroys $\text{GF}(2)$ linearity, while `s ^= s >> b` feeds MSBs back into LSBs before the next multiplication (destroying 2-adic/Hensel T-function invertibility), and XORing two independent chains `F(x) ^ G(x)` prevents inverting a single bijective round chain backwards.

### 3. `pcg-rxs` (Data-Dependent Shift + Multiplier)
Each branch evaluates `s = (x ^ K) * M1`, then `u = (((s >> 32) >> (s >> 60)) ^ s) * M2`, and `u ^ (u >> r_out)`:
- The shift amount `(s >> 60)` depends on the top 4 bits of a 64-bit product, forcing bit-blasting solvers into a 16-way barrel multiplexer sandwiched between two 64-bit multipliers.
- Using distinct random full-width constants `(K, M1, M2)` across two XORed branches `F(x) ^ G(x)` avoids algebraic self-cancellation and prevents single-branch backward inversion.

---

## Usage

```bash
# 1. Reproduce the 32-bit rotation decoupling flaw:
python3 point_func_gen.py --mode buggy32 --target 67676767 --checks 2 --seed 42

# 2. Hardened 64-bit dual mixer (zero modular fold invariants):
python3 point_func_gen.py --mode hardened --target 68686868686868 --checks 2 --rounds 2 --seed 42

# 3. Unrolled 21-round xorshift32 diamond DAG (63 chained XOR stages):
python3 point_func_gen.py --mode xorshift32 --target 0xdeadbeef --checks 2 --rounds 21 --seed 42

# 4. Hardened 64-bit unrolled xorshift diamond DAG + ARX odd-multiplier rounds:
python3 point_func_gen.py --mode xorshift-arx --target 0xdeadbeefcafebabe --checks 2 --rounds 6 --seed 42

# 5. Dual-branch PCG-RXS-M-XS data-dependent-shift point function:
python3 point_func_gen.py --mode pcg-rxs --target 0xdeadbeefcafebabe --checks 2 --seed 42
```

### CLI Options
| Flag | Default | Description |
|---|---:|---|
| `--target` | `67676767` | Secret integer `x*` (decimal or `0x...` hex; masked to 32 bits in `xorshift32` mode) |
| `--mode` | `hardened` | `buggy32`, `hardened`, `xorshift32`, `xorshift-arx`, or `pcg-rxs` |
| `--checks` | `2` | Number of OR-ed hash checks `(Hi(x) - Ci)` |
| `--rounds` | mode-dependent | `21` for `xorshift32`, `6` for `xorshift-arx`, `1` for `buggy32` / `hardened` / `pcg-rxs` |
| `--seed` | `None` | Optional integer PRNG seed for reproducible output |
| `--no-inline-pcg` | `False` | Emit `static inline` C helper functions instead of a single inline expression in 1-round `pcg-rxs` mode |

### Note on Practical Limitations
Point functions protect against **static and symbolic** recovery only when `x` is genuinely unknown to the analyst (e.g., an external secret, challenge token, or unreached state). If normal execution computes `x*` in plaintext before the guard, dynamic tracing/debugging will still observe `x*` directly in registers.
