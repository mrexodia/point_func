# 64-Bit Point-Function Generator (`point_func_gen.py`)

A standalone Python 3 generator for **SMT-hard 64-bit point functions** with data-flow-bound constants, supporting both a **`buggy32`** mode (which reproduces the 32-bit half-word decoupling flaw) and a **`hardened`** mode (which eliminates it).

## What This Construction Does

Given a secret 64-bit target `x*`, the generator emits a C guard of the form:

```c
if ((H1(x) - C1) | (H2(x) - C2)) {
    uint64_t magicalconstant = H3(x);
    ...
} else {
    // ONLY reached when x == x*
}
```

Each `Hi(x)` XORs **two distinct nonlinear mixers** `f(x) ^ g(x)`:
- `f(x) = p1 - op2(p1, r2)` where `p1 = (x - op1(x, r1)) * c1`
- `g(x) = p2 + op4(p2, r4)` where `p2 = (x + op3(x, r3)) * c2`

Unlike a single bijective mixer (such as SplitMix64, which can be inverted backwards step-by-step), XORing two different mixers acts like a feed-forward one-way construction while also defeating bit-blasting SMT solvers (Z3 / Bitwuzla) and MBA simplifiers.

### Practical Obfuscation Uses
- **Anti-symbolic-execution / anti-SMT guards:** Prevents Angr / Triton / Z3 / Bitwuzla from synthesizing the trigger input `x*`.
- **Anti-patching via data-flow binding:** Deriving `magicalconstant = H3(x)` inside the guarded block binds downstream computation (key material, jump-table indices, MBA constants) to `x` so flipping `JNZ -> JZ` fails unless `x*` is known.
- **Cold-state / trigger protection:** Hides expected state constants in control-flow flattening (CFF), VM dispatchers, or challenge-response checks.

---

## `buggy32` vs. `hardened`

### Why `buggy32` Breaks in Seconds ($2^{64} \to 2^{32}$)
When all rotations/shifts are `32` (`rol64(x, 32) == ror64(x, 32)` just swaps the upper and lower 32-bit halves `(hi, lo)` of `x`):
1. Let `S = (lo + hi) mod 2^32` (carry `c_s ∈ {0, 1}`) and `D = (lo - hi) mod 2^32` (borrow `b_d ∈ {0, 1}`).
2. `x + rol64(x, 32)` depends **only on `(S, c_s)`**, and `x - rol64(x, 32)` depends **only on `(D, b_d)`**, decoupling the two halves of `Hi(x) = F(D, b_d) ^ G(S, c_s)`.
3. For **any** 64-bit `p1`, `F = p1 - rol64(p1, 32)` always satisfies the exact invariant:
   ```c
   ((uint32_t)F + (uint32_t)(F >> 32)) == 0U || ((uint32_t)F + (uint32_t)(F >> 32)) == 0xffffffffU
   ```
4. Since `F = C ^ G(S, c_s)`, testing this invariant depends **only on `(S, c_s)`**, eliminating `D` completely. Either an exhaustive $2^{32} \times 2$ C scan (~3–4s on 1 core) or a SAT solver (CaDiCaL in ~9s) immediately recovers the unique `(S, c_s)`.
5. Once `(S, c_s)` is known, `L_lo = lo32(F) = lo32(C ^ G(S, c_s))` is fixed. Because `c1 < 2^32`, `L_lo ≡ 2·lo32(c1·D) - hi32(c1·D) + c1·b_d (mod 2^32)`, and since `2^33 ≡ -1 (mod 2^33 + 1)`, this lifts to `2·c1·D ≡ V (mod 2^33 + 1)` — solving `D` in **closed form in $O(1)$** (at most ~4 candidates) without even a second brute-force loop!

More generally, for any rotation amount `r`, `gcd(2^r - 1, 2^64 - 1) = 2^gcd(r, 64) - 1`. Even non-32 **even** rotations (e.g., `r = 16` or `r = 40`) still leak a `gcd(r, 64)`-bit modular invariant on `p - rol64(p, r)` modulo `2^gcd(r, 64) - 1`.

### How `hardened` Fixes It
- Samples four **strictly odd** rotation/shift amounts from `[7..57]` (`gcd(r, 64) == 1`), which reduces `gcd(2^r - 1, 2^64 - 1)` to `1` (zero modular invariant leaked) and eliminates all power-of-2 limb boundaries (2/4/8/16/32-bit).
- Enforces pairwise **non-complementary** rotation magnitudes (`min(r_i, 64 - r_i)` all distinct) so `rol(v, r)` and `ror(v, 64 - r)` never alias.
- Uses **balanced full-width 64-bit odd multipliers** (bit 63 set, Hamming weight 24–40) instead of 32-bit multipliers, preventing small-multiplier `lo`/`hi` folding.
- Supports `--rounds 2` (or higher) to compose multiple full nonlinear diffusion rounds per check.

---

## Usage

```bash
# 1. Reproduce the 32-bit rotation decoupling bug:
python3 scripts/point_func/point_func_gen.py --mode buggy32 --target 67676767 --checks 2 --seed 42

# 2. Generate a hardened point function (no 32-bit limb decoupling):
python3 scripts/point_func/point_func_gen.py --mode hardened --target 6767676767676767 --checks 2 --rounds 2 --seed 42

# 3. Hex target and custom check count:
python3 scripts/point_func/point_func_gen.py --mode hardened --target 0xdeadbeefcafebabe --checks 3 --seed 7
```

### CLI Options
| Flag | Default | Description |
|---|---:|---|
| `--target` | `67676767` | Secret 64-bit integer `x*` (decimal or `0x...` hex) |
| `--mode` | `hardened` | `buggy32` (32-bit rotation flaw) or `hardened` (non-32-bit rotations + 64-bit odd multipliers) |
| `--checks` | `2` | Number of OR-ed hash checks `(Hi(x) - Ci)` |
| `--rounds` | `1` | Number of mixer rounds per check (`2` recommended for extra diffusion) |
| `--seed` | `None` | Optional integer PRNG seed for reproducible output |

### Note on Practical Limitations
Point functions protect against **static and symbolic** recovery only when `x` is genuinely unknown to the analyst (e.g., an external secret, challenge token, or unreached state). If normal execution computes `x*` in plaintext before the guard, dynamic tracing/debugging will still observe `x*` directly in registers.
