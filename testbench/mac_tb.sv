`timescale 1ns/1ps

module mac_tb;

    // DUT signals
    logic clk;
    logic rst_n;
    logic mac_enable;
    logic mac_clear;
    logic mac_init;
    logic signed [31:0] corrected_bias;
    logic [7:0] activation;
    logic signed [7:0] weight;
    logic signed [31:0] accumulator;

    // Test counters
    integer pass_count = 0;
    integer directed_pass_count = 0;
    integer golden_pass_count = 0;
    integer vector_count = 0;

    // File handling variables
    integer file_handle;
    integer scan_status;

    // Python Golden Reference Verification variables
    integer test_rst_n;
    integer test_mac_init;
    integer test_mac_clear;
    integer test_mac_enable;
    integer test_corrected_bias;
    integer test_activation;
    integer test_weight;
    integer test_expected;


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

    // Waveform generation
    initial begin
        $dumpfile("dump.vcd");
        $dumpvars(0, mac_tb); // Dumps all signals in 'mac_tb' and everything inside it
    end


    // Used for directed test cases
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


        // Initialize counters
        pass_count = 0;
        directed_pass_count = 0;
        golden_pass_count = 0;
        vector_count = 0;

        // Directed testcases

        rst_n = 0;
        mac_enable = 0;
        mac_clear = 0;
        mac_init = 0;
        corrected_bias = 32'd0;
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
        // Whitebox test: directly initialize internal state
        @(negedge clk);
        dut.accumulator = 32'sh7FFFFFFF;
        check_accumulator(1, 1, 0, 0, 32'sd0, 8'd1, 8'sd1, -2147483648);

        directed_pass_count = pass_count;

        // Python golden reference verification

        // Initialize inputs
        rst_n = 0;
        mac_enable = 0;
        mac_clear = 0;
        mac_init = 0;
        corrected_bias = 32'd0;
        activation = 8'd0;
        weight = 8'sd0;



        // Waiting intentionally so that reset is applied properly.
        repeat(2) @(posedge clk);

        // Open Python-generated test vectors
        file_handle = $fopen(
            "verification/vectors/mac_vectors.txt",
            "r"
        );

        if(file_handle == 0)
            $fatal(1, "ERROR: Could not open mac_vectors.txt");

        $display("\nStarting Python Golden Reference Verification\n");

        // Read and apply each vector
        while(1) begin

            scan_status = $fscanf(
                file_handle,
                "%d %d %d %d %d %d %d %d\n",
                test_rst_n,
                test_mac_init,
                test_mac_clear,
                test_mac_enable,
                test_corrected_bias,
                test_activation,
                test_weight,
                test_expected
            );

            // Stop when no complete vector is available
            if(scan_status != 8)
                break;

            vector_count = vector_count + 1;

            // Drive inputs on falling edge
            @(negedge clk);

            rst_n = test_rst_n;
            mac_init = test_mac_init;
            mac_clear = test_mac_clear;
            mac_enable = test_mac_enable;

            corrected_bias = test_corrected_bias;
            activation = test_activation;
            weight = test_weight;

            // Check result after rising edge
            @(posedge clk);
            #1;

            if(accumulator === test_expected) begin

                $display(
                    "PASS | Vector %0d | Expected: %0d | Actual: %0d",
                    vector_count,
                    test_expected,
                    accumulator
                );

                pass_count = pass_count + 1;
                golden_pass_count = golden_pass_count + 1;;

            end else begin

                $fatal(
                    1,
                    "FAIL | Vector %0d | Expected: %0d | Actual: %0d",
                    vector_count,
                    test_expected,
                    accumulator
                );

            end

        end

        // Close vector file
        $fclose(file_handle);

        // Verification Summary
        $display("/n");
        $display("Directed tests  : %0d", directed_pass_count);
        $display("Golden vectors  : %0d", vector_count);

        $display("Directed passed : %0d", directed_pass_count);
        $display("Golden passed   : %0d", golden_pass_count);

        $display("Total passed    : %0d", pass_count);
        $display("Total failed    : %0d", directed_pass_count + vector_count - pass_count);

        $finish;

    end

endmodule
