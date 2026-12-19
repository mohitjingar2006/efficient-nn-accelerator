`timescale 1ns/1ps

module mac_tb;

    logic clk;
    logic rst_n;
    logic mac_enable;
    logic mac_clear;
    logic mac_init;
    logic signed [31:0] corrected_bias;
    logic [7:0] activation;
    logic signed [7:0] weight;
    logic signed [31:0] accumulator;
    integer pass_count = 0;

    mac dut(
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

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("dump.vcd");
        $dumpvars(0, mac_tb); // Dumps all signals in 'mac_tb' and everything inside it
    end

    task automatic check_accumulator(
            input logic test_rst_n,
            input logic test_enable,
            input logic test_clear,
            input logic test_init,
            input logic signed [31:0] test_corrected_bias,
            input logic [7:0] test_activation,
            input logic signed [7:0] test_weight,
            input logic signed [31:0] expected
    );


        @(negedge clk);
        rst_n = test_rst_n;
        mac_enable = test_enable;
        mac_clear = test_clear;
        mac_init = test_init;
        corrected_bias = test_corrected_bias;
        activation = test_activation;
        weight = test_weight;

        @(posedge clk);
        #1;
        if(expected === accumulator)begin
            $display("Test passed: Accumulator = %0d",accumulator);
            pass_count = pass_count + 1;
        end else begin
            $fatal(1,"Test failed: Expected = %0d  Actual = %0d", expected, accumulator);
        end
    endtask
        

    initial begin
        rst_n = 0;
        mac_enable = 0;
        mac_clear = 0;
        mac_init = 0;
        corrected_bias = 0;
        activation = 8'd0;
        weight = 8'sd0;

        // Waiting intentionally so that reset is applied properly.
        repeat(2) @(posedge clk);
        check_accumulator(0, 0, 0, 0, 32'sd0, 8'd0, 8'd0, 0);

        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd200, -8'sd5, -1000);
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd100, 8'sd3, -700);
        check_accumulator(1, 0, 0, 0, 32'sd0, 8'd50, -8'sd2, -700);

        // Checking for clear priority
        check_accumulator(1, 1, 1, 0, 32'sd0, 8'd10, 8'sd4, 0);
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd10, 8'sd4, 40);

        // Checking for reset priority
        check_accumulator(0, 1, 0, 0, 32'sd0, 8'd10, 8'sd4, 0);
        check_accumulator(0, 1, 1, 0, 32'sd0, 8'd10, 8'sd4, 0);
        
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd10, 8'sd4, 40);
        check_accumulator(1, 0, 1, 0, 32'sd0, 8'd0, 8'sd0, 0);

        // Checking for max positive product
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd255, 8'sd127, 32385);
        check_accumulator(1, 0, 1, 0, 32'sd0, 8'd0, 8'sd0, 0);

        // Checking for min product
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd255, -8'sd128, -32640);
        check_accumulator(1, 0, 1, 0, 32'sd0,  8'd0, 8'sd0, 0);
    
        // Checking positive bias initialization
        check_accumulator(1, 0, 0, 1, 32'sd500, 8'd0, 8'sd0, 500);

        // Checking negative bias initialization
        check_accumulator(1, 0, 0, 1, -32'sd200, 8'd0, 8'sd0, -200);

        // Checking initialization priority over enable
        check_accumulator(1, 1, 0, 1, 32'sd100, 8'd10, 8'sd5, 100);

        // Checking initialization priority over clear
        check_accumulator(1, 0, 1, 1, -32'sd300, 8'd0, 8'sd0, -300);

        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd10, 8'sd5, -250);


        check_accumulator(1, 0, 1, 0, 32'sd0,  8'd0, 8'sd0, 0);
        check_accumulator(1, 0, 0, 0, 32'sd0,  8'd0, 8'sd0, 0);
        // Checking for accumulator overflow condition
        // Whitebox test
        @(negedge clk);
        dut.accumulator = 32'sh7FFFFFFF;
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd1, 8'sd1, -2147483648);

        $display("No. of tests passed: %0d", pass_count);
        $finish;

    end

endmodule