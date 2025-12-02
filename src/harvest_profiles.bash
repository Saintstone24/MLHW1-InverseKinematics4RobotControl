#!/bin/bash

# Determine the absolute path of the script directory (src/)
SRC_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "Starting profile harvesting from: $SRC_DIR"
echo "----------------------------------------"
echo "Format: File | Peak CPU (%) | Peak RAM (MB) | Peak Carbon (kg) | Total Time (s) | Total Carbon (kg) | Total RAM Used (MB*s - approx)"
echo "----------------------------------------"

# Find all CSV files containing "profile" or "profiling" in their name
# Using -print0 to handle filenames with spaces
find "$SRC_DIR" -type f \( -name "*profile*.csv" -o -name "*profiling*.csv" \) -print0 | while IFS= read -r -d '' csv_file; do

    filename=$(basename "$csv_file")

    # Check if file is empty
    if [ ! -s "$csv_file" ]; then
        continue
    fi

    # Read header to find column indices
    # We expect columns like: time, cpu_percent, ram_mb, gpu_util, gpu_mem_mb, carbon_emissions_kg_total
    header=$(head -n 1 "$csv_file")

    # Initialize indices to -1 (not found)
    idx_cpu=-1
    idx_ram=-1
    idx_carbon=-1
    idx_time=-1

    # Parse header to find column indices (1-based for awk)
    # Using here-string <<< is standard bash for passing a variable as stdin
    IFS=',' read -r -a columns <<< "$header"
    for i in "${!columns[@]}"; do
        col_name=$(echo "${columns[$i]}" | tr -d '\r' | xargs) # trim whitespace
        if [[ "$col_name" == "cpu_percent" ]]; then idx_cpu=$((i+1)); fi
        if [[ "$col_name" == "ram_mb" ]]; then idx_ram=$((i+1)); fi
        if [[ "$col_name" == "carbon_emissions_kg_total" ]]; then idx_carbon=$((i+1)); fi
        if [[ "$col_name" == "time" ]]; then idx_time=$((i+1)); fi
    done

    # Extract Metrics using awk
    # We pass the indices as variables to awk
    stats=$(awk -F',' -v c="$idx_cpu" -v r="$idx_ram" -v k="$idx_carbon" -v t="$idx_time" '
    BEGIN {
        max_cpu = 0; max_ram = 0; max_carbon = 0;
        last_time = 0; last_carbon = 0; last_ram = 0;
        count = 0;
    }
    NR > 1 {
        # Peak CPU
        if (c != -1 && $c > max_cpu) max_cpu = $c;

        # Peak RAM
        if (r != -1 && $r > max_ram) max_ram = $r;

        # Peak Carbon (carbon is cumulative, so peak is just max value seen, likely last)
        # But checking every row handles potential weird logging
        if (k != -1 && $k > max_carbon) max_carbon = $k;

        # Track last values for totals
        if (t != -1) last_time = $t;
        if (k != -1) last_carbon = $k;
        if (r != -1) last_ram = $r;

        count++;
    }
    END {
        # Output format: max_cpu,max_ram,max_carbon,total_time,total_carbon
        # We handle missing columns by printing "N/A" if index was -1

        o_cpu = (c != -1) ? sprintf("%.2f", max_cpu) : "N/A";
        o_ram = (r != -1) ? sprintf("%.2f", max_ram) : "N/A";

        # Peak carbon isn"t really a standard metric (it accumulates), but user asked for it.
        # usually peak emission RATE is interesting, but we have total.
        # So peak cumulative is just total. We"ll output what was asked.
        o_carb_peak = (k != -1) ? sprintf("%.6f", max_carbon) : "N/A";

        o_time = (t != -1) ? sprintf("%.2f", last_time) : "N/A";
        o_carb_total = (k != -1) ? sprintf("%.6f", last_carbon) : "N/A";

        # Total RAM MB Used?
        # User asked for "total ram MB used (look at last row)".
        # Usually RAM used is a capacity, not a cumulative sum.
        # If they mean "RAM at end of script", that is last_ram.
        o_ram_final = (r != -1) ? sprintf("%.2f", last_ram) : "N/A";

        print o_cpu "|" o_ram "|" o_carb_peak "|" o_time "|" o_carb_total "|" o_ram_final
    }' "$csv_file")

    # Parse awk output
    IFS='|' read -r p_cpu p_ram p_carb p_time t_carb t_ram <<< "$stats"

    echo "$filename | $p_cpu | $p_ram | $p_carb | $p_time | $t_carb | $t_ram"

done

echo "----------------------------------------"
echo "Harvest complete."
