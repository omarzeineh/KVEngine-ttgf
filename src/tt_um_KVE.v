/*
 * Copyright (c) 2026 Omar Zaineh
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

// Pin map (Project 16 brief: vectors in on uio_in, output bytes on uio_out, status on uo_out)
//   ui_in[1]   start / write strobe  (rising edge: start a step, then one per input byte)
//   ui_in[0]   read strobe           (rising edge: advance to the next output byte)
//   ui_in[7:2] unused
//   uio_in     key / value / query byte (host drives while uio_oe = 0)
//   uio_out    output byte              (chip drives while uio_oe = 1, i.e. done)
//   uo_out[5]  ready      uo_out[4] busy      uo_out[3] done
//   uo_out[2:0] stage     uo_out[6] saturated uo_out[7] 0

module tt_um_KVE (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

  wire [5:0] status;
  wire       saturated;
  wire [7:0] kve_out;

  KVE kve (
      .in       (uio_in),
      .cntrl    (ui_in[1:0]),
      .out      (kve_out),
      .status   (status),
      .saturated(saturated),
      .ena      (ena),
      .clk      (clk),
      .rst_n    (rst_n)
  );

  wire done = status[3];

  assign uo_out  = {1'b0, saturated, status};
  assign uio_out = kve_out;
  assign uio_oe  = done ? 8'hFF : 8'h00;   // bidirectional pins drive out only while results are readable

  // List all unused inputs to prevent warnings
  wire _unused = &{ui_in[7:2], 1'b0};

endmodule
