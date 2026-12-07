<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

The design is a mixed-precision KV cache and attention engine for one decode step of a transformer. The host does the Q, K and V projections. It sends the new key, the new value and the query, and the chip returns the attention output softmax(q·Kᵀ/√d)·V over the cached tokens.

Fixed configuration:

| Parameter | Value |
|---|---|
| Cached tokens | 4 |
| Vector dimension | 4 |
| Query | 8-bit signed |
| Keys (new / old) | 8-bit / 4-bit |
| Values (new / old) | 8-bit / 4-bit |
| Score width | 12 bits (6 fractional) |
| Softmax | base-2 exponent, 16-entry lookup table |
| Output | 8-bit signed, same scale as the values |

**Age-tiered cache.** Tokens are kept in age order. The newest two tokens are stored at 8 bits. When a token ages past them, its key and value are requantised to 4 bits by a rounding shift with saturation (age-triggered compression). When the cache is full, the oldest token is replaced. Stored codes are aligned back to an 8-bit grid before use, so the query is always used at full precision.

**Datapath.** One shared 9×9 multiplier is reused across three phases:

1. **Scores:** the dot product q·k for each token, saturated to 12 bits. The saturation flag is set if any score clips.
2. **Weights:** w = 2^(−κ·(max − score)), with κ = log₂e/√d. The fractional part comes from a 16-entry lookup table and the integer part is applied as a shift. Empty slots after reset are excluded.
3. **Output:** Σw·v for each element, divided by Σw with a rounded shift-and-subtract divider.

One step takes 68 clock cycles of compute. DONE goes high 72 cycles after the rising edge of the last query strobe.

**Stages** (reported on uo_out[2:0]):

| Stage | Meaning |
|---|---|
| 0 | Idle, ready |
| 1 | Load key (4 bytes) |
| 2 | Load value (4 bytes) |
| 3 | Load query (4 bytes) |
| 4 | Compute scores |
| 5 | Compute weights |
| 6 | Compute output |
| 7 | Done, output ready to read |

**Pins**

| Pin | Direction | Function |
|---|---|---|
| ui[0] | in | READ strobe: advance to the next output byte |
| ui[1] | in | START / WRITE strobe: start a step, then write one byte per strobe |
| uio[7:0] | in, then out | Data bus: input bytes in stages 0–6, output bytes in stage 7 |
| uo[2:0] | out | Stage |
| uo[3] | out | DONE (stage 7) |
| uo[4] | out | BUSY (stages 4–6) |
| uo[5] | out | READY (stage 0) |
| uo[6] | out | SATURATED: a score clipped during the last step |
| uo[7] | out | Unused (0) |

The strobes pass through a two-flop synchroniser and are edge detected. Each pulse must stay high for at least 2 clocks and low for at least 2 clocks. The bidirectional pins drive out only in stage 7 (uio_oe = 0xFF). They are inputs at all other times.

## How to test

Use a 10 MHz clock and apply reset (rst_n low, then high). READY (uo[5]) should be 1 and the stage should be 0.

For each decode step:

1. Pulse ui[1] once to start. The stage becomes 1.
2. Write 12 bytes, one per ui[1] pulse. For each byte, set uio[7:0] first, then pulse ui[1]. Send the 4 key bytes, then the 4 value bytes, then the 4 query bytes, element 0 first, all as two's-complement int8.
3. Release the uio bus, i.e. stop driving it.
4. Wait for DONE (uo[3] = 1). BUSY is high while the engine computes, for 68 cycles.
5. Read uo[6] if you want the saturation flag for this step.
6. Read 4 output bytes. Read uio[7:0], then pulse ui[0], and repeat 4 times (element 0 first). After the 4th pulse the engine returns to stage 0 and the bus goes back to input.

A new start pulse while DONE is high also starts the next step without reading the output. READ pulses during loading and START pulses during compute are ignored.

The first steps after reset average over only the tokens loaded so far. After 4 steps the cache is full and every new token replaces the oldest one.

Simple checks:

- **Uniform:** load identical keys. The output is the mean of the cached values.
- **Zero query:** all scores are equal, so the output is again the mean of the values.
- **Skewed:** load one key aligned with the query and the others opposite to it. The output follows that token's value.

The cocotb testbench in `test/` compares every output byte with a bit-accurate Python model.

## External hardware

None. The Tiny Tapeout demo board's RP2040 (or any microcontroller) can drive ui[1:0] and uio[7:0] and read uo[7:0] and uio[7:0].
