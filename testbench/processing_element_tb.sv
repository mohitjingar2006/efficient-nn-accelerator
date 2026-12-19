`timescale 1ns/1ps

module processing_element_tb;

    logic clk;
    logic rst_n;
    logic mac_init;
    logic mac_clear;
    logic mac_enable;
    logic signed [31:0] corrected_bias;
    logic [7:0] activation;
    logic signed [7:0] weight;
    logic requantize_enable;
    logic [31:0] multiplier;
    logic [5:0] shift;
    logic [7:0] zero_point;
    logic [7:0] result;
    integer pass_count = 0;

    processing_element dut(
        .clk(clk),
        .rst_n(rst_n),
        .mac_init(mac_init),
        .mac_clear(mac_clear),
        .mac_enable(mac_enable),
        .corrected_bias(corrected_bias),
        .activation(activation),
        .weight(weight),
        .requantize_enable(requantize_enable),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("dump_pe.vcd");
        $dumpvars(0, processing_element_tb); // Dumps all signals in 'pe_tb' and everything inside it
    end

    task automatic check_pe(
        input logic test_rst_n,
        input logic test_mac_init,
        input logic test_mac_clear,
        input logic test_mac_enable,
        input logic signed [31:0] test_corrected_bias,
        input logic [7:0] test_activation,
        input logic signed [7:0] test_weight,
        input logic test_requantize_enable,
        input logic [31:0] test_multiplier,
        input logic [5:0] test_shift,
        input logic [7:0] test_zero_point,
        input logic [7:0] expected
    );

        @(negedge clk);
        rst_n = test_rst_n;
        mac_init = test_mac_init;
        mac_clear = test_mac_clear;
        mac_enable = test_mac_enable;
        corrected_bias = test_corrected_bias;
        activation = test_activation;
        weight = test_weight;
        requantize_enable = test_requantize_enable;
        multiplier = test_multiplier;
        shift = test_shift;
        zero_point = test_zero_point;
        
        @(posedge clk);
        #1;
        if(result === expected) begin
            $display("Test passed: Result = %0d",result);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1, "Test failed: Actual = %0d, Expected = %0d", 
                    result, expected);
        end

    endtask

    initial begin

        rst_n = 0;
        mac_init = 0;
        mac_clear = 0;
        mac_enable = 0;
        corrected_bias = 32'sd0;
        activation = 8'd0;
        weight = 8'd0;
        requantize_enable = 0;
        multiplier = 32'd0;
        shift = 1;
        zero_point = 8'd0;

        repeat(2) @(posedge clk);

        // Verifying reset priority
        check_pe(0, 1, 0, 0, 32'sd100, 8'd0, 8'sd0, 1, 32'd0, 6'd1, 8'd0, 8'd0);

        // Verifying clear priority over MAC enable
        check_pe(1, 0, 1, 1, 32'sd100, 8'd0, 8'sd0, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);

        // Verifying mac_init priority over clear and MAC enable
        check_pe(1, 1, 1, 1, 32'sd100, 8'd0, 8'sd0, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);

        // Positve weight and zero output zero point
        check_pe(1, 0, 0, 1, 32'sd100, 8'd10, 8'sd5, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd100, 8'd10, 8'sd5, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd100, 8'd0, 8'sd0, 1, 32'd1, 6'd1, 8'd0, 8'd100);

        // Negative weight and non-zero output zero point
        check_pe(0, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd500, 8'd20, -8'sd5, 1, 32'd1, 6'd1, 8'd100, 8'd250);

        // Boundary and Corner cases
        // Positive accumulator  overflow followed by negative output saturation
        check_pe(0, 1, 0, 0, 32'sd500, 8'd20, -8'sd5, 0, 32'd0, 6'd1, 8'd100, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd2147483647, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd2147483647, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        $display("Accumulator value: %0d", dut.accumulator);
        check_pe(1, 0, 0, 0, 32'sd2147483647, 8'd255, 8'sd127, 1, 32'd1, 6'd1, 8'd0, 8'd0);
        $display("Quantized value before saturation: %0d", dut.requantize_pe.quantized_value);

        // Upper saturation test
        check_pe(0, 1, 0, 0, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 1, 0, 0, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 1, 32'sd1000, 8'd255, 8'sd127, 0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_pe(1, 0, 0, 0, 32'sd1000, 8'd0, 8'sd0, 1, 32'd1, 6'd1, 8'd0, 8'd255);

        $display("Number of tests passed : %0d", pass_count);

        $finish;

    end

endmodule