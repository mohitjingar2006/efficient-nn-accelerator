`timescale 1ns/1ps

module pe_array_tb;

    parameter NUM_CHANNELS = 4;
    parameter NUM_SPATIAL = 4;

    // DUT signals
    logic clk;
    logic rst_n;
    logic mac_init;
    logic mac_clear;
    logic mac_enable;
    logic signed [31:0] corrected_bias [0:NUM_CHANNELS-1];
    logic [7:0] activation [0:NUM_SPATIAL-1];
    logic signed [7:0] weight [0:NUM_CHANNELS-1];
    logic requantize_enable;
    logic [31:0] multiplier[0:NUM_CHANNELS-1];
    logic [5:0] shift[0:NUM_CHANNELS-1];
    logic [7:0] zero_point;
    logic [7:0] result [0:NUM_SPATIAL-1][0:NUM_CHANNELS-1];


    // Test counters
    integer pass_count = 0;
    integer directed_pass_count = 0;
    integer golden_pass_count = 0;
    integer vector_count = 0;

    // File handling variables
    integer file_handle;
    integer scan_status;

    // Python Golden Reference Verification variables
    integer golden_rst_n;
    integer golden_mac_init;
    integer golden_mac_clear;
    integer golden_mac_enable;
    longint unsigned golden_corrected_bias[0:NUM_CHANNELS-1];
    integer golden_activation[0:NUM_SPATIAL-1];
    integer golden_weight[0:NUM_CHANNELS-1];
    integer golden_requantize_enable;
    integer golden_multiplier[0:NUM_CHANNELS-1];
    integer golden_shift[0:NUM_CHANNELS-1];
    integer golden_zero_point;
    integer golden_accumulator[0:NUM_SPATIAL-1][0:NUM_CHANNELS-1];
    integer golden_expected[0:NUM_SPATIAL-1][0:NUM_CHANNELS-1];
    integer golden_mismatch;

    logic signed [31:0] observed_accumulator [0:NUM_SPATIAL-1][0:NUM_CHANNELS-1];

    pe_array #(
        .NUM_SPATIAL(NUM_SPATIAL),
        .NUM_CHANNELS(NUM_CHANNELS)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .mac_init(mac_init),
        .mac_clear(mac_clear),
        .mac_enable(mac_enable),
        .requantize_enable(requantize_enable),
        .activation(activation),
        .weight(weight),
        .corrected_bias(corrected_bias),
        .multiplier(multiplier),
        .shift(shift),
        .zero_point(zero_point),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    // Waveform generation
    initial begin
        $dumpfile("dump_pe_array.vcd");
        $dumpvars(0, pe_array_tb); // Dumps all signals in 'pe_array_tb' and everything inside it
    end

    // For verifying accumulator state in the golden reference verification
    generate
        for (genvar i = 0; i < NUM_SPATIAL; i++) begin : OBS_SPATIAL
            for (genvar j = 0; j < NUM_CHANNELS; j++) begin : OBS_CHANNEL
                assign observed_accumulator[i][j] =
                    dut.SPATIAL[i].CHANNEL[j].pe.mac_pe.accumulator;
            end
        end
    endgenerate

    // Used for directed test cases  
    task automatic check_pe_array(
        input logic test_rst_n,
        input logic test_mac_init,
        input logic test_mac_clear,
        input logic test_mac_enable,
        input logic signed [31:0] test_corrected_bias [0:NUM_CHANNELS-1],
        input logic [7:0] test_activation [0:NUM_SPATIAL-1],
        input logic signed [7:0] test_weight [0:NUM_CHANNELS-1],
        input logic test_requantize_enable,
        input logic [31:0] test_multiplier [0:NUM_CHANNELS-1],
        input logic [5:0] test_shift [0:NUM_CHANNELS-1],
        input logic [7:0] test_zero_point,
        input logic [7:0] expected [0:NUM_SPATIAL-1][0:NUM_CHANNELS-1]   
    );

        integer i,j;
        logic mismatch;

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
        mismatch = 0;

        for(i = 0; i < NUM_SPATIAL; i++) begin
            for(j = 0; j < NUM_CHANNELS; j++) begin
                if(result[i][j] !== expected[i][j]) begin
                    $display("Mismatch at PE[%0d][%0d] : Actual = %0d, Expected = %0d",
                        i, j, result[i][j], expected[i][j]
                    );
                mismatch = 1;
                end
            end
        end

        if(mismatch) begin
            $fatal(1,"PE array test failed");
        end else begin
            $display("Test passed");
            pass_count = pass_count + 1;
        end

    endtask

    task automatic reset_signals();
        rst_n = 0;
        mac_init = 0;
        mac_clear = 0;
        mac_enable = 0;
        activation = '{default: '0};
        corrected_bias = '{default: '0};
        weight = '{default: '0};
        multiplier = '{default: '0};
        shift = '{default: 6'd1};
        requantize_enable = 0;
        zero_point = 8'd0;
        repeat(2)@(posedge clk);

        @(negedge clk);
        rst_n = 1;
    endtask

    initial begin

        // Initialize counters
        pass_count = 0;
        directed_pass_count = 0;
        golden_pass_count = 0;
        vector_count = 0;

        // Test 1: PE array initialization, MAC accumulation, and requantization
        reset_signals();
        check_pe_array(1, 1, 0, 0, 
                                '{default: 32'd100},
                                '{default: 8'd10},
                                '{default:8'sd2},
                                0,
                                '{default: 32'd1},
                                '{default: 6'd1}, 
                                8'd0,
                                '{default:'{default: 8'd0}}
                            );
        check_pe_array(1, 0, 0, 1, 
                                '{default: 32'd100},
                                '{default: 8'd10},
                                '{default:8'sd2},
                                0,
                                '{default: 32'd1},
                                '{default: 6'd1}, 
                                8'd0,
                                '{default:'{default: 8'd0}}
                            );
        check_pe_array(1, 0, 0, 0, 
                                '{default: 32'd100},
                                '{default: 8'd10},
                                '{default:8'sd2},
                                1,
                                '{default: 32'd1},
                                '{default: 6'd1}, 
                                8'd0,
                                '{default:'{default: 8'd60}}
                            );

        // Test 2: Independent activation and weight mapping across all PEs
        reset_signals();
        check_pe_array(
            1, 1, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd6,  8'd12, 8'd14, 8'd18},
                '{8'd6,  8'd13, 8'd14, 8'd17},
                '{8'd7,  8'd14, 8'd13, 8'd16},
                '{8'd8,  8'd15, 8'd12, 8'd15}
            }
        );

    // Verifying reset functionality during active operation
        check_pe_array(
            0, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 1, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd6,  8'd12, 8'd14, 8'd18},
                '{8'd6,  8'd13, 8'd14, 8'd17},
                '{8'd7,  8'd14, 8'd13, 8'd16},
                '{8'd8,  8'd15, 8'd12, 8'd15}
            }
        );


        // Test 3: Multiple MAC operations
        reset_signals();
        check_pe_array(
            1, 1, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        // MAC operation 1
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        // MAC operation 2
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        // MAC operation 3
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd8,  8'd16, 8'd12, 8'd14},
                '{8'd10, 8'd19, 8'd10, 8'd11},
                '{8'd11,  8'd22, 8'd9, 8'd8},
                '{8'd12,  8'd25, 8'd8, 8'd5}
            }
        );   

        // Test 4: Nonzero zero-point and upper saturation
        // Continues accumulation from Test 3
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd8,  8'd16, 8'd12, 8'd14},
                '{8'd10, 8'd19, 8'd10, 8'd11},
                '{8'd11,  8'd22, 8'd9, 8'd8},
                '{8'd12,  8'd25, 8'd8, 8'd5}
            }
        );
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd8,  8'd16, 8'd12, 8'd14},
                '{8'd10, 8'd19, 8'd10, 8'd11},
                '{8'd11,  8'd22, 8'd9, 8'd8},
                '{8'd12,  8'd25, 8'd8, 8'd5}
            }
        );
        check_pe_array(
            1, 0, 0, 1,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, -8'sd1, -8'sd2},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd8,  8'd16, 8'd12, 8'd14},
                '{8'd10, 8'd19, 8'd10, 8'd11},
                '{8'd11,  8'd22, 8'd9, 8'd8},
                '{8'd12,  8'd25, 8'd8, 8'd5}
            }
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd10, 32'd20, 32'd30, 32'd40},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd10, 8'sd20, -8'sd10, -8'sd20},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd220,
            '{
                '{8'd231,  8'd242, 8'd229, 8'd228},
                '{8'd234, 8'd248, 8'd226, 8'd222},
                '{8'd237,  8'd254, 8'd223, 8'd220},
                '{8'd240,  8'd255, 8'd220, 8'd220}
            }
        );                

        // Test 5: Verifying mac_init priority over clear and MAC enable
        reset_signals();
        check_pe_array(
            1, 1, 1, 1,
            '{32'd20, 32'd40, 32'd60, 32'd80},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, 8'sd3, 8'sd4},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd20, 32'd40, 32'd60, 32'd80},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, 8'sd3, 8'sd4},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{
                '{8'd10, 8'd20, 8'd30, 8'd40},
                '{8'd10, 8'd20, 8'd30, 8'd40},
                '{8'd10, 8'd20, 8'd30, 8'd40},
                '{8'd10, 8'd20, 8'd30, 8'd40}
            }
        );

        // Test 6: Verifying clear priority over MAC enable
        reset_signals();
        check_pe_array(
            1, 1, 0, 0,
            '{32'd20, 32'd40, 32'd60, 32'd80},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, 8'sd3, 8'sd4},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 1, 1,
            '{32'd20, 32'd40, 32'd60, 32'd80},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, 8'sd3, 8'sd4},
            0,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );
        check_pe_array(
            1, 0, 0, 0,
            '{32'd20, 32'd40, 32'd60, 32'd80},
            '{8'd2, 8'd3, 8'd4, 8'd5},
            '{8'sd1, 8'sd2, 8'sd3, 8'sd4},
            1,
            '{default: 32'd1},
            '{default: 6'd1},
            8'd0,
            '{default: '{default: 8'd0}}
        );

        directed_pass_count = pass_count;

        // Python golden reference verification

        reset_signals();

        // Open Python-generated test vectors
        file_handle = $fopen(
            "verification/vectors/pe_array_vectors.txt",
            "r"
        );

        if(file_handle == 0)
            $fatal(1, "ERROR: Could not open pe_array_vectors.txt");

        $display("\nStarting Python Golden Reference Verification\n");  

        // Read and apply each vector
        while(1) begin

            scan_status = 0;
            scan_status += $fscanf(file_handle,
                            "%d %d %d %d ",
                            golden_rst_n, golden_mac_init, golden_mac_clear, golden_mac_enable);
            for(int i = 0; i < NUM_CHANNELS; i++) begin
                scan_status += $fscanf(file_handle, "%d", golden_corrected_bias[i]);
            end

            for(int i = 0; i < NUM_SPATIAL; i++) begin
                scan_status += $fscanf(file_handle, "%d", golden_activation[i]);
            end            

            for(int i = 0; i < NUM_CHANNELS; i++) begin
                scan_status += $fscanf(file_handle, "%d", golden_weight[i]);
            end
            
            scan_status += $fscanf(file_handle, "%d", golden_requantize_enable);

            for(int i = 0; i < NUM_CHANNELS; i++) begin
                scan_status += $fscanf(file_handle, "%d", golden_multiplier[i]);
            end

            for(int i = 0; i < NUM_CHANNELS; i++) begin
                scan_status += $fscanf(file_handle, "%d", golden_shift[i]);
            end

            scan_status += $fscanf(file_handle, "%d", golden_zero_point);

            for(int i = 0; i < NUM_SPATIAL; i++) begin
                for(int j = 0; j < NUM_CHANNELS; j++) begin
                    scan_status += $fscanf(file_handle,"%d", golden_accumulator[i][j]);
                end
            end

            for(int i = 0; i < NUM_SPATIAL; i++) begin
                for(int j = 0; j < NUM_CHANNELS; j++) begin
                    scan_status += $fscanf(file_handle,"%d", golden_expected[i][j]);
                end
            end


            // Stop when no complete vector is available
            if(scan_status != 58)
                break;

            vector_count = vector_count + 1;

            // Drive inputs on falling edge
            @(negedge clk);

            rst_n = golden_rst_n;
            mac_init = golden_mac_init;
            mac_clear = golden_mac_clear;
            mac_enable = golden_mac_enable;
            for(int j = 0; j < NUM_CHANNELS; j++) begin
                corrected_bias[j] = golden_corrected_bias[j];
            end

            for(int i = 0; i < NUM_SPATIAL; i++) begin
                activation[i] = golden_activation[i];
            end

            for(int j = 0; j < NUM_CHANNELS; j++) begin
                weight[j] = golden_weight[j];
            end

            requantize_enable = golden_requantize_enable;

            for(int j = 0; j < NUM_CHANNELS; j++) begin
                multiplier[j] = golden_multiplier[j];
            end

            for(int j = 0; j < NUM_CHANNELS; j++) begin
                shift[j] = golden_shift[j];
            end

            zero_point = golden_zero_point;

            // Check result after rising edge
            @(posedge clk);
            #1;
            golden_mismatch = 0;

            for(int i = 0; i < NUM_SPATIAL; i++) begin
                for(int j = 0; j < NUM_CHANNELS; j++) begin
                    if(result[i][j] !== 8'(golden_expected[i][j]) || observed_accumulator[i][j] !== golden_accumulator[i][j]) begin // Either mismatch should fail verification    
                        $display("Mismatch at PE[%0d][%0d] : Actual_result = %0d, Expected_result = %0d, Actual_accumulator_value = %0d, Expected_accumulator_value = %0d",
                            i, j, result[i][j], golden_expected[i][j], observed_accumulator[i][j], golden_accumulator[i][j]
                        );
                    golden_mismatch = 1;
                    end
                end
            end

            if(golden_mismatch) begin
                $fatal(1,"PE array test failed");
            end else begin
                $display("Test passed");
                pass_count = pass_count + 1;
                golden_pass_count = golden_pass_count + 1;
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


