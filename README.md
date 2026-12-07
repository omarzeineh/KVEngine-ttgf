![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg) ![](../../workflows/fpga/badge.svg)

# Mixed-Precision KV Cache and Attention Engine

A Tiny Tapeout GF180 design (1×2 tile) that computes one decode step of transformer attention,

```
o = softmax(q · Kᵀ / √d) · V
```

over a small on-chip KV cache. Keys and values are stored at different precisions by age. The newest tokens are kept at 8 bits and are requantised to 4 bits as they age (age-triggered compression). The host does the Q, K and V projections and sends the vectors over the 8-bit bidirectional bus.

CCEN 621/785, Project 16. Author: Omar Zaineh.

- [Datasheet: how it works and how to test it](docs/info.md)

## At a glance

| Parameter | Value |
|---|---|
| Cached tokens | 4: 2 new (8-bit), 2 old (4-bit) |
| Vector dimension | 4 |
| Query | 8-bit signed, full precision against both tiers |
| Keys, new / old | 8 bit / 4 bit |
| Values, new / old | 8 bit / 4 bit |
| Scores | 12 bits, 6 fractional, saturating |
| Softmax | base-2 exponent, 16-entry lookup table |
| Output | 4 × 8-bit signed |
| Clock | 10 MHz on the board, hardened at a 50 ns period |

| Result | Value |
|---|---|
| Output error vs floating-point attention (MAE, ±1 scale) | 0.013 |
| Fixed INT4 baseline (Python model, 32 bits per token) | 0.019 |
| Cache storage per token | 48 bits (64 for a plain INT8 cache) |
| Compute cycles per query (BUSY) | 68 |
| Latency, last query strobe edge to DONE | 72 cycles (7.2 µs at 10 MHz) |
| Standard-cell area | 96,598 µm² |
| Utilisation, cells / core | 89% |
| Gross utilisation, cells / die (112,783 µm²) | 85.6% |
| Setup slack at 50 ns, typical corner | +10.23 ns |
| Worst setup slack at the 100 ns board clock, all corners | +18.04 ns |
| Hold slack, all corners | ≥ +0.40 ns |
| cocotb tests, RTL and gate level | 11 / 11 pass |

## How it works

```mermaid
flowchart LR
    BUS[uio_in] --> BUF[Input buffer]
    BUF --> NEW[New tier<br/>2 tokens, 8-bit K/V]
    NEW -- age: requantise 8 to 4 bit --> OLD[Old tier<br/>2 tokens, 4-bit K/V]
    BUF -- query --> SEL[Operand select<br/>align codes to 8-bit grid]
    NEW --> SEL
    OLD --> SEL
    SEL --> MUL[Shared 9x9 multiplier<br/>and accumulator]
    MUL --> SC[Stage 4: scores]
    MUL --> WT[Stage 5: weights]
    MUL --> OUT[Stage 6: weighted sum<br/>and divide]
    SC --> REG[Score / weight registers]
    WT --> REG
    REG --> SEL
    OUT --> OBUS[uio_out]
```

1. **Cache and ageing.** Each new key and value enters the 8-bit tier. On every new token, the oldest 8-bit entry is requantised to 4 bits (rounding shift with saturation) and moves to the old tier, and the oldest old entry is replaced.
2. **Scores.** Every stored code is shifted left onto a common 8-bit grid, so the 8-bit query is used at full precision against both tiers. Each score is the dot product q·k, kept at 6 fraction bits and saturated to 12 bits.
3. **Softmax.** The weights are w = 2^(−κ·(s_max − s)), with κ = log₂e / √d, so no separate 1/√d scaling is needed. The integer part of the exponent is a right shift and the fraction indexes a 16-entry table. Empty slots after reset get weight 0.
4. **Output.** For each element the engine accumulates Σ w·v, then divides by Σ w with an 8-cycle shift-and-subtract divider, rounded to nearest.

One 9×9 multiplier is shared by all three compute stages, and a 3-bit stage register sequences the step. The precisions, cache size, dimension and score width are parameters of `KVE.v`; the values above are the taped-out configuration.

## Pins and protocol

| Pin | Direction | Function |
|---|---|---|
| ui[0] | in | READ strobe: advance to the next output byte |
| ui[1] | in | START / WRITE strobe: start a step, then write one byte per pulse |
| uio[7:0] | in, then out | data bus: input bytes, then output bytes while DONE is high |
| uo[2:0] | out | stage (0 idle, 1–3 load K/V/Q, 4–6 compute, 7 done) |
| uo[3] | out | DONE |
| uo[4] | out | BUSY |
| uo[5] | out | READY |
| uo[6] | out | SATURATED: a score clipped during the last step |

One decode step:

1. Pulse ui[1] to start.
2. Write 12 bytes, one per ui[1] pulse: 4 key bytes, 4 value bytes, 4 query bytes (int8, element 0 first).
3. Release the bus and wait for DONE.
4. Read uio[7:0] and pulse ui[0], four times.

Each strobe must be high for at least 2 clocks and low for at least 2 clocks. The full protocol is in the [datasheet](docs/info.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/KVE.v` | the engine: cache, datapath and stage controller |
| `src/tt_um_KVE.v` | Tiny Tapeout wrapper and pin mapping |
| `src/config.json` | hardening configuration (CLOCK_PERIOD 50 ns) |
| `test/test.py` | 11 cocotb tests |
| `test/kve_model.py` | bit-accurate Python model used as the reference |
| `test/tb.v`, `test/Makefile` | testbench and simulation setup |
| `docs/info.md` | datasheet |
| `info.yaml` | Tiny Tapeout project information |

## Running the tests

Requires Python 3 and Icarus Verilog.

```sh
cd test
pip install -r requirements.txt
make -B
```

The run should end with `TESTS=11 PASS=11 FAIL=0`. Each test compares every output byte and the saturation flag with the Python model. `test_metrics` prints the MAE, cycles per query and bits per token.

| Test | Checks |
|---|---|
| test_reset_idle | reset state, bus as input |
| test_fill_age_wrap_replacement | fill from empty, ageing to 4 bits, wrap and token replacement |
| test_uniform_scores | identical keys give the mean of the values |
| test_zero_query | zero query, partly filled and full cache |
| test_skewed_scores | one aligned key dominates the output |
| test_signed_extrema | −128 and +127 in keys, values and query |
| test_saturation | largest dot products stay inside 12 bits |
| test_reset_mid_step | reset while loading and while computing |
| test_ignored_strobes | READ while loading and START while busy are ignored |
| test_restart_without_read | a new step from DONE keeps the previous token |
| test_metrics | 40 random steps: error, cycles and storage |

Gate-level simulation, after hardening:

```sh
cp ../runs/wokwi/final/pnl/tt_um_KVE.pnl.v gate_level_netlist.v
make -B GATES=yes PDK_ROOT=<path to the PDK>
```

GitHub Actions runs the RTL tests on every push and the gate-level tests after the GDS build.

## About Tiny Tapeout

Tiny Tapeout is an educational project that makes it easier and cheaper to get digital and analog designs manufactured on a real chip. See [tinytapeout.com](https://tinytapeout.com) and the [FAQ](https://tinytapeout.com/faq/).
