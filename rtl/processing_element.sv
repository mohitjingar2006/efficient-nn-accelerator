`timescale 1ns/1ps

module processing_element(
    input logic clk,
    input logic rst_n,
    input logic mac_init,
    input logic mac_clear,
    input logic mac_enable,
    input logic signed [31:0] corrected_bias,
    input logic [7:0] activation,
    input logic signed [7:0] weight,
    input logic requantize_enable,
    input logic [31:0] multiplier,
    input logic [5:0] shift,
    input logic [7:0] zero_point,
    output logic [7:0] result
);

    logic signed [31:0] accumulator;

    mac mac_pe(
        .clk(clk),
        .rst_n(rst_n),
        .mac_enable(mac_enable),
        .mac_clear(mac_clear),
        .mac_init(mac_init),
        .corrected_bias(corrected_bias),
        .activation(activation),
        .weight(weight),
        .accumulator(accumulator)
    );

    requantize requantize_pe(
        .clk(clk),
        .rst_n(rst_n),
        .requantize_enable(requantize_enable),
        .accumulator(accumulator),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

endmodule
