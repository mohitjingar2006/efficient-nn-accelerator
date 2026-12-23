`timescale 1ns/1ps

module requantize(
    input logic clk,
    input logic rst_n,
    input logic requantize_enable,
    input logic signed [31:0] accumulator,
    input logic [31:0] multiplier,
    input logic [5:0] shift,
    input logic [7:0] zero_point,
    output logic [7:0] result
);

logic signed [32:0] multiplier_ext;
logic signed [63:0] product;

logic signed [63:0] floor_value;
logic [63:0] remainder;
logic [63:0] half_value;

logic signed [63:0] rounded_value;
logic signed [64:0] zero_point_ext;
logic signed [64:0] quantized_value;
logic [7:0] clamped_value;

assign multiplier_ext = $signed({1'b0, multiplier});
assign zero_point_ext = $signed({57'b0,zero_point});

assign product = multiplier_ext * accumulator;
assign floor_value = product >>> shift;
assign remainder = product - (floor_value <<< shift);
assign half_value = (64'd1 << (shift-1));

always_comb begin
    if((remainder > half_value) || ((remainder == half_value) && (floor_value[0]))) begin
        rounded_value = floor_value + 64'sd1;
    end else begin
        rounded_value = floor_value;
    end
end

assign quantized_value = 
    $signed({rounded_value[63], rounded_value}) + zero_point_ext;

// Saturation logic
always_comb begin
    if(quantized_value > 65'sd255) begin
        clamped_value = 8'd255;
    end else if(quantized_value < zero_point_ext) begin
        clamped_value = zero_point;
    end else begin
        clamped_value = quantized_value[7:0];
    end
end

always_ff @(posedge clk) begin
    if(!rst_n) begin
        result <= 0;
    end else if(requantize_enable) begin
        result <= clamped_value;
    end
end

endmodule
