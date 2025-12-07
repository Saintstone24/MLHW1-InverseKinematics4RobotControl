#!/usr/bin/env python3
import os
import pandas as pd
import datetime

def format_seconds(seconds):
    """
    Helper function to convert raw seconds into Days, Hours, Minutes, Seconds.
    """
    seconds = int(round(seconds))
    days = seconds // 86400
    remaining_seconds = seconds % 86400
    hours = remaining_seconds // 3600
    remaining_seconds %= 3600
    minutes = remaining_seconds // 60
    secs = remaining_seconds % 60
    return f"{days}d {hours}h {minutes}m {secs}s"

def find_and_sum_simulation_time(start_directory="."):
    """
    Recursively searches for CSVs containing 'prof'.
    1. Looks for 'duration'.
    2. If not found, looks for 'time' (excluding 'timestamp').
    3. Sums the MAX value (assuming cumulative time) in seconds.
    """

    filename_substring = "prof"
    cumulative_seconds = 0.0
    files_processed_count = 0

    print(f"{'File Name':<35} | {'Column Used':<20} | {'Max Seconds':<12}")
    print("-" * 75)

    for root, dirs, files in os.walk(start_directory):
        for file in files:
            # Filter for 'prof' files and ensure it is a CSV
            if filename_substring.lower() in file.lower() and file.lower().endswith(".csv"):

                file_path = os.path.join(root, file)

                try:
                    df = pd.read_csv(file_path)
                    found_column = None

                    # --- PRIORITY 1: Look for "Duration" ---
                    for col in df.columns:
                        if "duration" in col.lower():
                            found_column = col
                            break

                    # --- PRIORITY 2: Look for "Time" (if Duration not found) ---
                    # Must strictly exclude 'timestamp'
                    if not found_column:
                        for col in df.columns:
                            col_lower = col.lower()
                            if "time" in col_lower and "timestamp" not in col_lower:
                                found_column = col
                                break

                    # --- Processing ---
                    if found_column:
                        # Convert to numeric, coerce errors to NaN
                        numeric_series = pd.to_numeric(df[found_column], errors='coerce')

                        max_val = numeric_series.max()

                        if pd.notna(max_val):
                            print(f"{file:<35} | {found_column:<20} | {max_val:<12.2f}")
                            cumulative_seconds += max_val
                            files_processed_count += 1
                        else:
                            print(f"{file:<35} | {found_column:<20} | No Data")
                    else:
                        # Optional: Print if no valid time column was found
                        print(f"{file:<35} | {'[NO MATCH]':<20} | -")
                        pass

                except Exception as e:
                    print(f"Error reading {file}: {e}")

    # --- Final Output ---
    print("-" * 75)
    print(f"Processing Complete.")
    print(f"Total files processed: {files_processed_count}")
    print(f"TOTAL SECONDS:       {cumulative_seconds:,.2f} s")
    print(f"FORMATTED DURATION:  {format_seconds(cumulative_seconds)}")

if __name__ == "__main__":
    find_and_sum_simulation_time(".")
