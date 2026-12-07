# SPDX-FileCopyrightText: © 2024 Tiny Tapeout
# SPDX-License-Identifier: Apache-2.0
#
# cocotb tests for tt_um_KVE (CCEN 621/785 Project 16).
# Every output byte and the saturation flag are compared with the bit-accurate
# Python model in kve_model.py. Only the official Tiny Tapeout pins are used,
# so the same tests run on RTL and on the gate-level netlist (make GATES=yes).
#
# Pin protocol
#   ui_in[1]  start / write strobe (rising edge)   ui_in[0]  read strobe (rising edge)
#   uio_in    input byte                           uio_out   output byte (uio_oe = FF while done)
#   uo_out    [6] saturated [5] ready [4] busy [3] done [2:0] stage

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

from kve_model import CONFIGS, KVE, float_attention

CFG_NAME = "default"                           # taped-out design: 4 tokens x 4 dims
CFG = CONFIGS[CFG_NAME]
DIM, N = CFG["dim"], CFG["N"]
CLK_NS = 100                                   # 10 MHz board clock
START, READ = 1, 0                             # ui_in bit positions


# ---------------------------------------------------------------- pin helpers
def u8(sig):
    return sig.value.to_unsigned()


def status(dut):
    s = u8(dut.uo_out)
    return dict(stage=s & 7, done=(s >> 3) & 1, busy=(s >> 4) & 1,
                ready=(s >> 5) & 1, sat=(s >> 6) & 1, bit7=(s >> 7) & 1)


def s8(b):
    return b - 256 if b > 127 else b


async def start_clock_and_reset(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    await reset(dut)
    cocotb.start_soon(monitor(dut))


async def reset(dut):
    dut.ui_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)


async def pulse(dut, bit, high=3, low=3):
    """Strobe a ui_in bit: high for `high` clocks, then low for `low` clocks."""
    dut.ui_in.value = u8(dut.ui_in) | (1 << bit)
    await ClockCycles(dut.clk, high)
    dut.ui_in.value = u8(dut.ui_in) & ~(1 << bit) & 0xFF
    await ClockCycles(dut.clk, low)


async def send(dut, byte):
    dut.uio_in.value = byte & 0xFF
    await pulse(dut, START)


async def wait_done(dut, limit=5000):
    for cycles in range(1, limit + 1):
        await ClockCycles(dut.clk, 1)
        if status(dut)["done"]:
            return cycles
    raise AssertionError("engine never reached done")


async def monitor(dut):
    """Interface assertions checked on every falling clock edge after reset."""
    while True:
        await FallingEdge(dut.clk)
        if dut.rst_n.value != 1:
            continue
        st = status(dut)
        oe = u8(dut.uio_oe)
        assert st["bit7"] == 0, "uo_out[7] must be 0"
        assert st["ready"] == (st["stage"] == 0), f"ready wrong in stage {st['stage']}"
        assert st["busy"] == (st["stage"] in (4, 5, 6)), f"busy wrong in stage {st['stage']}"
        assert st["done"] == (st["stage"] == 7), f"done wrong in stage {st['stage']}"
        assert oe == (0xFF if st["done"] else 0x00), f"uio_oe={oe:02x} in stage {st['stage']}"
        if not st["done"]:
            assert u8(dut.uio_out) == 0, "uio_out must be 0 while the pins are inputs"


async def load(dut, kb, vb, qb, read_during_load=False):
    await pulse(dut, START)
    assert status(dut)["stage"] == 1, "start strobe must enter LOAD K"
    for j, b in enumerate(kb + vb + qb):
        await send(dut, b)
        if read_during_load and j % 3 == 0:
            await pulse(dut, READ)               # must be ignored
    dut.uio_in.value = 0                         # host releases the bus


async def read_output(dut):
    out = []
    for _ in range(DIM):
        assert u8(dut.uio_oe) == 0xFF
        out.append(s8(u8(dut.uio_out)))
        await pulse(dut, READ)
    st = status(dut)
    assert st["stage"] == 0 and st["ready"], "engine must return to idle after the last byte"
    return out


async def step(dut, model, kb, vb, qb, **kw):
    """One decode step on the chip and in the model; compares output and flag."""
    await load(dut, kb, vb, qb, kw.get("read_during_load", False))
    cycles = await wait_done(dut)
    sat = status(dut)["sat"]
    out = await read_output(dut)
    exp, exp_sat = model.step(kb, vb, qb)
    assert out == exp, f"output {out} != model {exp}"
    assert sat == exp_sat, f"saturated={sat}, model={exp_sat}"
    return out, cycles


def rvec(rnd, lo=-127, hi=127):
    return [rnd.randint(lo, hi) for _ in range(DIM)]


# ---------------------------------------------------------------- tests
@cocotb.test()
async def test_reset_idle(dut):
    """Reset and idle: ready, stage 0, bus as input, outputs deterministic."""
    await start_clock_and_reset(dut)
    st = status(dut)
    assert st["ready"] and st["stage"] == 0 and not st["busy"] and not st["done"] and not st["sat"]
    assert u8(dut.uio_oe) == 0 and u8(dut.uio_out) == 0
    await pulse(dut, READ)                       # read strobe in idle is ignored
    assert status(dut)["stage"] == 0


@cocotb.test()
async def test_fill_age_wrap_replacement(dut):
    """Fill from empty, then wrap twice: ageing (precision downgrade), age wrap and token replacement."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(11)
    for _ in range(2 * N + 2):
        await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))


@cocotb.test()
async def test_uniform_scores(dut):
    """Identical keys in every slot: equal weights, output = mean of the stored values."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(12)
    k = rvec(rnd)
    for _ in range(N):
        out, _ = await step(dut, model, k, rvec(rnd), rvec(rnd))


@cocotb.test()
async def test_zero_query(dut):
    """Zero query: every score is 0, so attention is uniform over the valid tokens."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(13)
    for _ in range(N - 1):
        await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))
    await step(dut, model, rvec(rnd), rvec(rnd), [0] * DIM)
    await step(dut, model, rvec(rnd), rvec(rnd), [0] * DIM)    # also with a full cache


@cocotb.test()
async def test_skewed_scores(dut):
    """One key aligned with the query, all others opposite: that token takes most of the weight."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(14)
    k = [127 if j % 2 == 0 else -127 for j in range(DIM)]
    anti = [-x for x in k]
    for _ in range(N - 1):
        await step(dut, model, anti, [0] * DIM, rvec(rnd))
    v = [100 if j % 2 == 0 else -100 for j in range(DIM)]
    out, _ = await step(dut, model, k, v, k)
    # score gap = 2 * dim * (127/128)^2 / sqrt(dim); with only 4-8 dims the top weight is ~0.9
    assert all(o * x > 0 and abs(o) >= 70 for o, x in zip(out, v)), f"output {out} should follow {v}"


@cocotb.test()
async def test_signed_extrema(dut):
    """Bytes at -128 and +127 in keys, values and query."""
    await start_clock_and_reset(dut)
    model = KVE(CFG)
    ext = [[-128] * DIM, [127] * DIM, [(-128, 127)[j % 2] for j in range(DIM)]]
    for kb in ext:
        for vb in ext:
            await step(dut, model, kb, vb, ext[(len(kb) + vb[0]) % 3])


@cocotb.test()
async def test_saturation(dut):
    """Largest aligned dot products: the score stays inside 12 bits, so the flag must stay low."""
    await start_clock_and_reset(dut)
    model = KVE(CFG)
    big = [127] * DIM
    await step(dut, model, big, big, big)
    await step(dut, model, big, [-127] * DIM, [-127] * DIM)
    await step(dut, model, [-128] * DIM, big, big)
    assert status(dut)["sat"] == 0


@cocotb.test()
async def test_reset_mid_step(dut):
    """Reset during loading and during compute: the engine and cache start over."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(15)
    for _ in range(2):
        await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))
    # reset half-way through the key bytes
    await pulse(dut, START)
    for b in rvec(rnd)[: DIM // 2]:
        await send(dut, b)
    await reset(dut)
    assert status(dut)["ready"]
    model = KVE(CFG)
    await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))
    # reset during compute
    await load(dut, rvec(rnd), rvec(rnd), rvec(rnd))
    for _ in range(200):
        await ClockCycles(dut.clk, 1)
        if status(dut)["busy"]:
            break
    assert status(dut)["busy"], "engine should be computing"
    await reset(dut)
    model = KVE(CFG)
    await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))


@cocotb.test()
async def test_ignored_strobes(dut):
    """Malformed sequences: read strobes while loading, start strobes while busy."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(16)
    await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd), read_during_load=True)
    kb, vb, qb = rvec(rnd), rvec(rnd), rvec(rnd)
    await load(dut, kb, vb, qb)
    for _ in range(200):
        await ClockCycles(dut.clk, 1)
        if status(dut)["busy"]:
            break
    await pulse(dut, START, 2, 2)                 # start while busy must be ignored
    await wait_done(dut)
    out = await read_output(dut)
    exp, _ = model.step(kb, vb, qb)
    assert out == exp


@cocotb.test()
async def test_restart_without_read(dut):
    """Start a new step from done without reading: the previous token stays stored."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(17)
    kb, vb, qb = rvec(rnd), rvec(rnd), rvec(rnd)
    await load(dut, kb, vb, qb)
    await wait_done(dut)
    model.step(kb, vb, qb)                        # output abandoned, cache updated
    await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))
    await step(dut, model, rvec(rnd), rvec(rnd), rvec(rnd))


@cocotb.test()
async def test_metrics(dut):
    """Course metrics: output error vs float attention, cycles per query, bits per token."""
    await start_clock_and_reset(dut)
    model, rnd = KVE(CFG), random.Random(18)
    hist, errs, cyc = [], [], []
    for _ in range(40):
        kb, vb, qb = rvec(rnd), rvec(rnd), rvec(rnd)
        out, cycles = await step(dut, model, kb, vb, qb)
        hist = ([(kb, vb)] + hist)[:N]
        ref = float_attention(hist, qb, DIM)
        errs += [abs(o - r) / 128 for o, r in zip(out, ref)]
        cyc.append(cycles + 6)                    # wait_done starts after the last strobe's 3 high + 3 low clocks
    h = N // 2
    bits = (h * DIM * (CFG["nkp"] + CFG["nvp"]) + (N - h) * DIM * (CFG["okp"] + CFG["ovp"])) / N
    mae = sum(errs) / len(errs)
    dut._log.info(f"[{CFG_NAME}] output MAE vs float attention = {mae:.4f} (values in [-1, 1])")
    dut._log.info(f"[{CFG_NAME}] cycles from the last query strobe edge to done = {max(cyc)} (68 compute cycles + synchroniser)")
    dut._log.info(f"[{CFG_NAME}] cache data bits per token = {bits:.1f}")
    assert mae < 0.06, "output error larger than expected"
