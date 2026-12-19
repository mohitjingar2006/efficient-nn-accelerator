`timescale 1ns/1ps

module requantize_tb;

    logic clk;
    logic rst_n;
    logic requantize_enable;
    logic signed [31:0] accumulator;
    logic [31:0] multiplier;
    logic [5:0] shift;
    logic [7:0] zero_point;
    logic [7:0] result;
    integer pass_count = 0;

    requantize dut(
        .clk(clk),
        .rst_n(rst_n),
        .requantize_enable(requantize_enable),
        .accumulator(accumulator),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("dump_requantize.vcd");
        $dumpvars(0, requantize_tb); // Dumps all signals in 'requantize_tb' and everything inside it
    end

    task automatic check_requantize(
                input logic test_rst_n,
                input logic test_enable, 
                input logic signed [31:0] test_accumulator,
                input logic [31:0] test_multiplier,
                input logic [5:0] test_shift,
                input logic [7:0] test_zero_point,
                input logic [7:0] expected_result
    );
        @(negedge clk);
        rst_n = test_rst_n;
        requantize_enable = test_enable;
        accumulator = test_accumulator;
        multiplier = test_multiplier;
        shift = test_shift;
        zero_point = test_zero_point;

        @(posedge clk);
        #1;
        if(expected_result === result)begin
            $display("Test passed: Result = %0d",result);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1,"Test failed: Expected = %0d  Actual = %0d", expected_result, result);
        end

    endtask

    initial begin 
        rst_n = 0;
        requantize_enable = 0;
        accumulator = 32'sd0;
        multiplier = 32'd0;
        shift = 6'd1;
        zero_point = 8'd0;

        repeat(2) @(posedge clk);
        // Verifying reset behaviour
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        // Verifying enable behaviour
        check_requantize(1, 1, 32'sd100, 32'd200, 6'd6, 8'd0, 8'd255);
        // Verifying hold behaviour
        check_requantize(1, 0, -32'sd100, 32'd200, 6'd6, 8'd127, 8'd255);
        // Verifying reset piority
        check_requantize(0, 1, 32'sd100, 32'd200, 6'd6, 8'd0, 8'd0);
        // Verifying zero-point clamping 
        check_requantize(1, 1, -32'sd100, 32'd200, 6'd1, 8'd127, 8'd127);

        // Verifying rounding behavior
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd10, 32'd43, 6'd2, 8'd127, 8'd235);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd10, 32'd43, 6'd3, 8'd127, 8'd181);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd2, 8'd127, 8'd127);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd5, 8'd127, 8'd127);

        // Verifying overflow behaviour
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd2147483647, 32'd4294967295, 6'd1, 8'd255, 8'd255);
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd2147483647, 32'd4294967295, 6'd1, 8'd127, 8'd127);
        check_requantize(1, 1, 32'sd1, 32'd426, 6'd2, 8'd127, 8'd233);

        // Negative rounding intermediate
        check_requantize(1, 1, -32'sd10, 32'd43, 6'd2, 8'd127, 8'd127);
        $display("Negative rounding intermediate: %0d", dut.rounded_value);

        // Verifying multiplier's extreme cases
        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, 32'sd2147483647, 32'd4294967295, 6'd1, 8'd255, 8'd255);
        $display("Product: %0d", dut.product);

        check_requantize(0, 0, 32'sd0, 32'd0, 6'd1, 8'd0, 8'd0);
        check_requantize(1, 1, -32'sd2147483648, 32'd4294967295, 6'd1, 8'd127, 8'd127);
        $display("Product: %0d", dut.product);

        $display("No. of tests passed: %0d", pass_count);

        $finish;
        
    end

endmodule