module KVE # (
    parameter dim = 4, //powers of two
    parameter query_precision = 8,
    parameter new_key_precision = 8,
    parameter old_key_precision = 4,
    parameter new_value_precision = 8,
    parameter old_value_precision = 4;
    parameter num_tokens = 4,
    parameter score_length = 12,
    parameter address_bits = $clog2(num_tokens),
    parameter buffer_pointer_bits = $clog2(dim)
) (
    input  wire [7:0] in,
    input  wire [1:0] cntrl,
    output wire [7:0] out,
    output wire [5:0] status,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

wire start;
wire read;

assign start = cntrl[1];
assign read  = cntrl[0];

wire ready;
wire busy;
wire done;
wire error;
wire valid;
reg [2:0] stage;

assign status[5] = ready;
assign status[4] = busy;
assign status[3] = done;
assign status[2:0] = stage;

// STAGES:
// 000 -> WAITING FOR START
// 001 -> LOAD K
// 010 -> LOAD V
// 011 -> LOAD Q
// 100 -> CALC SCORES
// 101 -> CALC WEIGHTS
// 110 -> CALC OUTPUT
// 111 -> READ OUTPUT

integer i = 0;

reg [dim*new_key_precision-1:0] new_keys [0:(num_tokens/2)-1];
reg [dim*old_key_precision-1:0] old_keys [0:(num_tokens/2)-1];

reg [dim*new_value_precision-1:0] new_vals [0:(num_tokens/2)-1];
reg [dim*old_value_precision-1:0] old_vals [0:(num_tokens/2)-1];

reg [dim*query_precision-1:0] Q;

reg [address_bits-1:0] address;
reg [buffer_pointer_bits-1:0] buffer_pointer; //also used as pointer for the buffers and what not

reg [dim*query_precision-1:0] input_buffer;
reg [dim*query_precision-1:0] output_buffer;

reg [score_length-1:0] scores [0:num_tokens-1];




always @(posedge clk) begin
    if (!rst_n) begin
        for (i = 0; i<num_tokens/2; i++) begin
            new_keys[i] <= 0;
            old_keys[i] <= 0;
            new_vals[i] <= 0;
            old_vals[i] <= 0;
        end
        for (i = 0; i<num_tokens; i++) begin
            scores[i] <= 0;
        end
        Q <= (dim*query_precision)'b0;
        current_count <= 0;
        input_buffer <= 0;
        output_buffer <= 0;
        stage <= 0;
        address <= 0;
        buffer_pointer <= 0;
    end
    else if (!busy && start) begin
        busy <= 1;
        stage <= 3'b1;
    end
    else if (!busy && read) begin
        busy <= 1;
        stage <= 3'b7;
    end
    else if (busy) begin
        else if (stage == 3'b1) begin
            //read into buffer
            buffer_pointer <= buffer_pointer + 1;
            if (buffer_pointer == dim-1) begin
                //shift values of K then write buffer values to K
                stage <= 3'b2;
            end
        end
        else if (stage == 3'b2) begin
            //read into buffer
            buffer_pointer <= buffer_pointer + 1;
            if (buffer_pointer == dim-1) begin
                //shift values of V then write buffer values to V
                stage <= 3'b3;
            end
        end
        else if (stage == 3'b3) begin
            //read into buffer
            buffer_pointer <= buffer_pointer + 1;
            if (buffer_pointer == dim-1) begin
                //load buffer into Q
                stage <= 3'b4;
            end
        end
        else if (stage == 3'b4) begin
            //perform multiplication and addition (could add a register in between the multiplication and summation to cut the path) 
            address <= address + 1;
            if (address == num_tokens-1) begin
                //normalize using LUT
                address <= 0;
                stage <= 3'b5;
            end
        end
        else if (stage == 3'b5) begin
            //not sure about softmax logic
        end
        else if (stage == 3'b6) begin
        end
        else if (stage == 3'b7) begin
        end
    end
end


endmodule