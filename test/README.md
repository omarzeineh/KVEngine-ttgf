# Tests for tt_um_KVE

The cocotb tests in [test.py](test.py) drive the design through the Tiny Tapeout pins only, so the same tests run on the RTL and on the gate-level netlist. Every output byte and the saturation flag of every decode step are compared with the bit-accurate Python model in [kve_model.py](kve_model.py). A monitor also checks the status pins and the bus direction on every falling clock edge.

## Files

| File | Contents |
|---|---|
| `test.py` | the 11 cocotb tests and the pin-protocol helpers |
| `kve_model.py` | bit-accurate Python model of `KVE.v` and the floating-point reference |
| `tb.v` | testbench that instantiates `tt_um_KVE` |
| `Makefile` | RTL and gate-level simulation setup |
| `requirements.txt` | Python packages (cocotb, pytest) |
| `tb.gtkw` | GTKWave view of the main signals |

## How to run

Requires Python 3 and Icarus Verilog.

```sh
pip install -r requirements.txt
make -B
```

The run should end with `TESTS=11 PASS=11 FAIL=0`. `test_metrics` also logs the output error against floating-point attention, the latency per query and the cache bits per token.

To run the gate-level simulation, first harden the project, then copy the netlist and point `PDK_ROOT` at the PDK:

```sh
cp ../runs/wokwi/final/pnl/tt_um_KVE.pnl.v gate_level_netlist.v
make -B GATES=yes PDK_ROOT=<path to the PDK>
```

GitHub Actions runs the RTL tests on every push and the gate-level tests after the GDS build.

## Viewing the waveforms

```sh
gtkwave tb.fst tb.gtkw
```

or

```sh
surfer tb.fst
```
