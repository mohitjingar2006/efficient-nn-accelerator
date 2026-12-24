`timescale 1ns/1ps

module pe_array #(
    parameter NUM_SPATIAL = 4,
    parameter NUM_CHANNELS = 4
)(
    input logic clk,
    input logic rst_n,
    input logic mac_init,
    input logic mac_clear,
    input logic mac_enable,
    input logic signed [31:0] corrected_bias [0:NUM_CHANNELS-1],
    input logic [7:0] activation [0:NUM_SPATIAL-1],
    input logic signed [7:0] weight [0:NUM_CHANNELS-1],
    input logic requantize_enable,
    input logic [31:0] multiplier[0:NUM_CHANNELS-1],
    input logic [5:0] shift[0:NUM_CHANNELS-1],
    input logic [7:0] zero_point,
    output logic [7:0] result [0:NUM_SPATIAL-1][0:NUM_CHANNELS-1]  
);

generate
    
    for(genvar i = 0; i < NUM_SPATIAL; i++) begin : SPATIAL
        for(genvar j = 0; j < NUM_CHANNELS; j++) begin : CHANNEL
            processing_element pe (
                .clk(clk),
                .rst_n(rst_n),
                .mac_init(mac_init),
                .mac_clear(mac_clear),
                .mac_enable(mac_enable),
                .corrected_bias(corrected_bias[j]),
                .activation(activation[i]),
                .weight(weight[j]),
                .requantize_enable(requantize_enable),
                .multiplier(multiplier[j]),
                .shift(shift[j]),
                .zero_point(zero_point),
                .result(result[i][j])               
            );
        end
    end

endgenerate

endmodule
