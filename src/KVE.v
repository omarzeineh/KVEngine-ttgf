// KVE.v - mixed-precision KV cache and attention engine (CCEN 621/785 Project 16)
//
// One decode step per command:
//   start pulse -> dim key bytes -> dim value bytes -> dim query bytes
//   (each byte: put it on `in`, then pulse cntrl[1])
//   -> engine computes -> stage 7 / done
//   -> read output bytes from `out`, pulse cntrl[0] after each byte.
//
// Cache: tokens ordered by age. The newest num_tokens/2 tokens are kept at the
// "new" precisions; when a token ages past them it is requantised to the "old"
// precisions (age-triggered compression). The oldest token is replaced.
//
// Number format: all bytes are signed 8-bit, value = code / 128.
// Scores are fixed point with score_frac fraction bits and saturate to score_length.
// Softmax: base-2 exponent with a 16-entry table; 1/sqrt(dim) is folded into KAPPA.
// Requires dim >= 4 (KAPPA fits 8 bits) and score_frac >= 4.
// Output: weighted sum divided once per element by the sum of weights.

module KVE #(
    parameter dim                 = 4,   // power of two
    parameter query_precision     = 8,   // all precisions 2..8
    parameter new_key_precision   = 8,
    parameter old_key_precision   = 4,
    parameter new_value_precision = 8,
    parameter old_value_precision = 4,
    parameter num_tokens          = 4,   // even, power of two
    parameter score_length        = 12,
    parameter score_frac          = 6,   // fraction bits of a score
    parameter address_bits        = $clog2(num_tokens),
    parameter buffer_pointer_bits = $clog2(dim)
) (
    input  wire [7:0] in,
    input  wire [1:0] cntrl,      // [1] start / write strobe, [0] read strobe
    output wire [7:0] out,
    output wire [5:0] status,     // [5] ready, [4] busy, [3] done, [2:0] stage
    output reg        saturated,  // a score saturated during the last step (sticky per step)
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

// ---------------------------------------------------------------- constants
localparam H      = num_tokens / 2;              // tokens kept at the new precisions
localparam CNT_W  = $clog2(num_tokens + 1);
localparam ACC_W  = 18 + ((buffer_pointer_bits > address_bits) ? buffer_pointer_bits : address_bits);
localparam SUM_W  = 8 + address_bits + 1;
localparam SHIFT  = 14 - score_frac;              // Q1.7 x Q1.7 = Q2.14 -> score_frac
localparam integer SMAX = (1 << (score_length - 1)) - 1;
localparam integer SMIN = -(1 << (score_length - 1));

// log2(e)/sqrt(dim) with 8 fraction bits
function integer kappa_q8;
    input integer d;
    begin
        case (d)
            1:  kappa_q8 = 369;
            2:  kappa_q8 = 261;
            4:  kappa_q8 = 185;
            8:  kappa_q8 = 131;
            16: kappa_q8 = 92;
            default: kappa_q8 = 65;
        endcase
    end
endfunction
localparam [8:0] KAPPA = kappa_q8(dim) & 9'h1FF;

// 2^(-f/16) * 255
function [7:0] exp_lut;
    input [3:0] f;
    begin
        case (f)
            4'd0:  exp_lut = 8'd255;  4'd1:  exp_lut = 8'd244;
            4'd2:  exp_lut = 8'd234;  4'd3:  exp_lut = 8'd224;
            4'd4:  exp_lut = 8'd214;  4'd5:  exp_lut = 8'd205;
            4'd6:  exp_lut = 8'd197;  4'd7:  exp_lut = 8'd188;
            4'd8:  exp_lut = 8'd180;  4'd9:  exp_lut = 8'd173;
            4'd10: exp_lut = 8'd165;  4'd11: exp_lut = 8'd158;
            4'd12: exp_lut = 8'd152;  4'd13: exp_lut = 8'd145;
            4'd14: exp_lut = 8'd139;  default: exp_lut = 8'd133;
        endcase
    end
endfunction

// Requantise an 8-bit-aligned signed value to a p-bit code:
// rounding arithmetic shift by (8-p), then saturation. Code is in the low p bits.
function automatic [7:0] requant;
    input signed [7:0] a;
    input integer p;
    reg signed [9:0] r;
    integer sh;
    begin
        sh = 8 - p;
        if (sh == 0) r = a;
        else         r = (a + (1 << (sh - 1))) >>> sh;
        if (r > (1 << (p - 1)) - 1) r = (1 << (p - 1)) - 1;
        if (r < -(1 << (p - 1)))    r = -(1 << (p - 1));
        requant = r[7:0];
    end
endfunction

// ---------------------------------------------------------------- control inputs
// two-flop synchroniser + rising-edge detect for both strobes
reg [2:0] start_s, read_s;
always @(posedge clk) begin
    if (!rst_n) begin
        start_s <= 3'b0;
        read_s  <= 3'b0;
    end else begin
        start_s <= {start_s[1:0], cntrl[1]};
        read_s  <= {read_s[1:0],  cntrl[0]};
    end
end
wire start = start_s[1] & ~start_s[2];
wire read  = read_s[1]  & ~read_s[2];

// ---------------------------------------------------------------- state
reg [2:0] stage;
// STAGES:
// 000 -> WAITING FOR START
// 001 -> LOAD K
// 010 -> LOAD V
// 011 -> LOAD Q
// 100 -> CALC SCORES
// 101 -> CALC WEIGHTS
// 110 -> CALC OUTPUT
// 111 -> READ OUTPUT

wire ready = (stage == 3'd0);
wire busy  = (stage == 3'd4) | (stage == 3'd5) | (stage == 3'd6);
wire done  = (stage == 3'd7);

assign status[5]   = ready;
assign status[4]   = busy;
assign status[3]   = done;
assign status[2:0] = stage;

integer i;

reg [dim*new_key_precision-1:0]   new_keys [0:H-1];
reg [dim*old_key_precision-1:0]   old_keys [0:num_tokens-H-1];
reg [dim*new_value_precision-1:0] new_vals [0:H-1];
reg [dim*old_value_precision-1:0] old_vals [0:num_tokens-H-1];

reg [address_bits-1:0]        address;          // token index (= age) in compute stages
reg [buffer_pointer_bits-1:0] buffer_pointer;   // byte / element index
reg [CNT_W-1:0]               count;            // tokens stored, 0..num_tokens

reg [dim*8-1:0] input_buffer;     // incoming bytes; holds the query in stages 4-5 and the output in 6-7

reg [score_length-1:0] scores  [0:num_tokens-1];   // scores in stage 4, overwritten by weights in stage 5
reg signed [score_length-1:0] max_score;
reg [SUM_W-1:0]        sum;

reg signed [ACC_W-1:0] acc;       // dot product / weighted sum; low byte reused as the dividend in the divide
reg                    div_phase;
reg [2:0]              bitcnt;
reg [SUM_W:0]          rem;
reg [7:0]              quo;
reg                    neg;

// ---------------------------------------------------------------- ingest / aging conversions
// complete vector including the byte arriving this cycle (byte 0 ends in bits [7:0])
wire [dim*8-1:0] in_vec = {in, input_buffer[dim*8-1:8]};

wire [dim*new_key_precision-1:0]   key_in;     // incoming key at new precision
wire [dim*new_value_precision-1:0] val_in;     // incoming value at new precision
wire [dim*old_key_precision-1:0]   key_aged;   // oldest new key, requantised to old precision
wire [dim*old_value_precision-1:0] val_aged;   // oldest new value, requantised to old precision

genvar g;
generate
    for (g = 0; g < dim; g = g + 1) begin : conv
        wire [7:0] kq = requant(in_vec[g*8 +: 8], new_key_precision);
        wire [7:0] vq = requant(in_vec[g*8 +: 8], new_value_precision);
        assign key_in[g*new_key_precision +: new_key_precision]     = kq[new_key_precision-1:0];
        assign val_in[g*new_value_precision +: new_value_precision] = vq[new_value_precision-1:0];

        wire [7:0] k_old_raw = new_keys[H-1][g*new_key_precision +: new_key_precision];
        wire [7:0] v_old_raw = new_vals[H-1][g*new_value_precision +: new_value_precision];
        wire [7:0] k_old_al  = k_old_raw << (8 - new_key_precision);
        wire [7:0] v_old_al  = v_old_raw << (8 - new_value_precision);
        wire [7:0] ka = requant(k_old_al, old_key_precision);
        wire [7:0] va = requant(v_old_al, old_value_precision);
        assign key_aged[g*old_key_precision +: old_key_precision]     = ka[old_key_precision-1:0];
        assign val_aged[g*old_value_precision +: old_value_precision] = va[old_value_precision-1:0];
    end
endgenerate

// ---------------------------------------------------------------- datapath
// element buffer_pointer of token address, aligned to the 8-bit grid (code << (8-p))
wire                    tok_new   = (address < H);
wire [address_bits-1:0] old_idx   = address - H;
wire                    tok_valid = (address < count);

wire [7:0] q_byte = input_buffer[buffer_pointer*8 +: 8];
wire [7:0] q_rq   = requant(q_byte, query_precision);
wire [7:0] q_raw  = q_rq & ((1 << query_precision) - 1);
wire [7:0] nk_raw = new_keys[address][buffer_pointer*new_key_precision +: new_key_precision];
wire [7:0] ok_raw = old_keys[old_idx][buffer_pointer*old_key_precision +: old_key_precision];
wire [7:0] nv_raw = new_vals[address][buffer_pointer*new_value_precision +: new_value_precision];
wire [7:0] ov_raw = old_vals[old_idx][buffer_pointer*old_value_precision +: old_value_precision];

wire [7:0] q_bits = q_raw << (8 - query_precision);
wire [7:0] k_bits = tok_new ? (nk_raw << (8 - new_key_precision))   : (ok_raw << (8 - old_key_precision));
wire [7:0] v_bits = tok_new ? (nv_raw << (8 - new_value_precision)) : (ov_raw << (8 - old_value_precision));

wire signed [7:0]  q_al = q_bits;
wire signed [7:0]  k_al = k_bits;
wire signed [7:0]  v_al = v_bits;

// score difference for stage 5 in 1/16 steps, saturated to 8 bits (beyond that the weight is 0)
wire [score_length:0]          diff;
wire [score_length:0]          diff16 = diff >> (score_frac - 4);
wire [7:0]                     diff_c = (diff16 > 255) ? 8'd255 : diff16[7:0];

// one shared multiplier and adder: query x key in stage 4, weight x value in stage 6
wire signed [score_length-1:0] sc_t  = scores[address];
wire [7:0]                     w_t   = sc_t[7:0];                 // weight stored over the score
wire signed [8:0]              mul_a = (stage == 3'd4) ? {q_al[7], q_al} :
                                       (stage == 3'd5) ? {1'b0, KAPPA[7:0]} : {1'b0, w_t};
wire signed [8:0]              mul_b = (stage == 3'd4) ? {k_al[7], k_al} :
                                       (stage == 3'd5) ? {1'b0, diff_c} : {v_al[7], v_al};
wire signed [17:0]             prod  = mul_a * mul_b;
wire signed [ACC_W-1:0]        acc_nx = acc + prod;

// stage 4: score of the token, saturated to score_length
wire signed [ACC_W-1:0] dot_sh    = acc_nx >>> SHIFT;
wire                    score_hi  = (dot_sh > SMAX);
wire                    score_lo  = (dot_sh < SMIN);
wire signed [score_length-1:0] score_new = score_hi ? SMAX[score_length-1:0] :
                                           score_lo ? SMIN[score_length-1:0] :
                                           dot_sh[score_length-1:0];

// stage 5: weight = 2^(-kappa * (max - score)), table for the fraction, shift for the integer part
// (uses the shared multiplier: prod = diff_c * KAPPA, 12 fraction bits)
assign                         diff  = {max_score[score_length-1], max_score} - {sc_t[score_length-1], sc_t};
wire [17:0]                    y     = prod;
wire [17:0]                    y_int = y >> 12;
wire [3:0]                     y_frc = y[11:8];
wire [7:0]                     w_new = (!tok_valid || y_int >= 8) ? 8'd0 : (exp_lut(y_frc) >> y_int[2:0]);

// stage 6: final sum of the element, then a shift-and-subtract divide by the weight sum
wire signed [ACC_W-1:0] fin     = tok_valid ? acc_nx : acc;
wire [ACC_W-1:0]        fin_abs = fin[ACC_W-1] ? -fin : fin;
wire [ACC_W-1:0]        num     = fin_abs + (sum >> 1);           // + sum/2 rounds to nearest
wire [SUM_W:0]          r2      = {rem[SUM_W-1:0], acc[7]};
wire                    ge      = (r2 >= {1'b0, sum});
wire [7:0]              quo_nx  = {quo[6:0], ge};
wire signed [9:0]       res     = neg ? -$signed({2'b0, quo_nx}) : $signed({2'b0, quo_nx});
wire [7:0]              res8    = (res > 127) ? 8'd127 : res[7:0];

assign out = done ? input_buffer[buffer_pointer*8 +: 8] : 8'h00;

// ---------------------------------------------------------------- control
always @(posedge clk) begin
    if (!rst_n) begin
        stage          <= 3'd0;
        address        <= 0;
        buffer_pointer <= 0;
        count          <= 0;
        div_phase      <= 1'b0;
        saturated      <= 1'b0;
        input_buffer   <= 0;
        max_score      <= 0;
        sum            <= 0;
        acc            <= 0;
        bitcnt         <= 0;
        rem            <= 0;
        quo            <= 0;
        neg            <= 1'b0;
        // every register is cleared, including the cache, so gate-level simulation has no
        // unknown values (empty slots are already excluded by count)
        for (i = 0; i < num_tokens; i = i + 1)
            scores[i] <= 0;
        for (i = 0; i < H; i = i + 1) begin
            new_keys[i] <= 0;
            new_vals[i] <= 0;
        end
        for (i = 0; i < num_tokens - H; i = i + 1) begin
            old_keys[i] <= 0;
            old_vals[i] <= 0;
        end
    end
    else if ((ready || done) && start) begin
        stage          <= 3'd1;
        buffer_pointer <= 0;
        saturated      <= 1'b0;
    end
    else begin
        case (stage)
        3'd1, 3'd2, 3'd3: if (start) begin           // LOAD K / V / Q: one byte per strobe
            input_buffer   <= in_vec;
            buffer_pointer <= buffer_pointer + 1'b1;
            if (buffer_pointer == dim - 1) begin
                buffer_pointer <= 0;
                if (stage == 3'd1) begin             // shift keys, age the oldest new key
                    for (i = num_tokens - H - 1; i > 0; i = i - 1) old_keys[i] <= old_keys[i-1];
                    old_keys[0] <= key_aged;
                    for (i = H - 1; i > 0; i = i - 1) new_keys[i] <= new_keys[i-1];
                    new_keys[0] <= key_in;
                    stage <= 3'd2;
                end
                else if (stage == 3'd2) begin        // shift values, age the oldest new value
                    for (i = num_tokens - H - 1; i > 0; i = i - 1) old_vals[i] <= old_vals[i-1];
                    old_vals[0] <= val_aged;
                    for (i = H - 1; i > 0; i = i - 1) new_vals[i] <= new_vals[i-1];
                    new_vals[0] <= val_in;
                    if (count != num_tokens) count <= count + 1'b1;
                    stage <= 3'd3;
                end
                else begin                           // query stays in input_buffer, start scoring
                    address   <= 0;
                    acc       <= 0;
                    max_score <= SMIN[score_length-1:0];
                    stage     <= 3'd4;
                end
            end
        end

        3'd4: begin                                  // CALC SCORES: dim cycles per token
            if (buffer_pointer == dim - 1) begin
                scores[address] <= score_new;
                if (tok_valid && (score_hi || score_lo)) saturated <= 1'b1;
                if (tok_valid && score_new > max_score) max_score <= score_new;
                acc            <= 0;
                buffer_pointer <= 0;
                if (address == num_tokens - 1) begin
                    address <= 0;
                    sum     <= 0;
                    stage   <= 3'd5;
                end else
                    address <= address + 1'b1;
            end else begin
                acc            <= acc_nx;
                buffer_pointer <= buffer_pointer + 1'b1;
            end
        end

        3'd5: begin                                  // CALC WEIGHTS: one token per cycle
            scores[address]  <= {{(score_length-8){1'b0}}, w_new};
            sum              <= sum + w_new;
            if (address == num_tokens - 1) begin
                address        <= 0;
                buffer_pointer <= 0;
                acc            <= 0;
                div_phase      <= 1'b0;
                stage          <= 3'd6;
            end else
                address <= address + 1'b1;
        end

        3'd6: begin                                  // CALC OUTPUT: per element, accumulate then divide
            if (!div_phase) begin
                if (tok_valid) acc <= acc_nx;
                if (address == num_tokens - 1) begin
                    address   <= 0;
                    neg       <= fin[ACC_W-1];
                    rem       <= num[ACC_W-1:8];            // < sum, since the quotient is < 256
                    acc       <= {{(ACC_W-8){1'b0}}, num[7:0]};
                    quo       <= 0;
                    bitcnt    <= 3'd7;
                    div_phase <= 1'b1;
                end else
                    address <= address + 1'b1;
            end else begin
                rem <= ge ? r2 - {1'b0, sum} : r2;
                acc <= acc << 1;
                quo <= quo_nx;
                if (bitcnt == 0) begin
                    input_buffer[buffer_pointer*8 +: 8] <= res8;
                    acc       <= 0;
                    div_phase <= 1'b0;
                    if (buffer_pointer == dim - 1) begin
                        buffer_pointer <= 0;
                        stage          <= 3'd7;
                    end else
                        buffer_pointer <= buffer_pointer + 1'b1;
                end else
                    bitcnt <= bitcnt - 1'b1;
            end
        end

        3'd7: if (read) begin                        // READ OUTPUT: one byte per read strobe
            if (buffer_pointer == dim - 1) begin
                buffer_pointer <= 0;
                stage          <= 3'd0;
            end else
                buffer_pointer <= buffer_pointer + 1'b1;
        end

        default: ;
        endcase
    end
end

endmodule
