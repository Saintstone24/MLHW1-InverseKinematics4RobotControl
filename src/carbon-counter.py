import os
import pandas as pd

def find_and_sum_emissions_in_grams(start_directory="."):
    """
    Recursively searches for CSVs containing 'prof'.
    Finds columns with keywords (emission, carbon, kg, g).
    Converts 'kg' columns to grams (x1000).
    Aggregates the total in grams.
    """

    # --- Configuration ---
    filename_substring = "prof"

    # We look for columns containing ANY of these strings
    # Note: 'g' is very broad (matches 'rating', 'length'), so we check it last if possible
    search_keywords = ["emission", "carbon", "kg"]

    cumulative_total_grams = 0.0
    files_processed_count = 0

    print(f"{'File Name':<35} | {'Column':<20} | {'Raw Max':<10} | {'Unit':<5} | {'Grams (Calculated)'}")
    print("-" * 105)

    # --- Recursive Search ---
    for root, dirs, files in os.walk(start_directory):
        for file in files:
            # Check for 'prof' in filename and ensures it is a csv
            if filename_substring.lower() in file.lower() and file.lower().endswith(".csv"):

                file_path = os.path.join(root, file)

                try:
                    df = pd.read_csv(file_path)

                    found_column = None
                    multiplier = 1
                    unit_label = "g"

                    # --- Column Discovery ---
                    # We check columns to see if they match our keywords
                    for col in df.columns:
                        col_lower = col.lower()

                        # Check if any keyword matches
                        if any(keyword in col_lower for keyword in search_keywords):
                            found_column = col

                            # --- Unit Detection Logic ---
                            # If column name has 'kg', treat as Kilograms -> Convert to Grams
                            if "kg" in col_lower:
                                multiplier = 1000.0
                                unit_label = "kg"
                            else:
                                # Otherwise assume it's grams (or raw 'emission' count treated as g)
                                multiplier = 1.0
                                unit_label = "g"

                            # Stop after finding the first valid column in this file
                            break

                    # --- Processing Values ---
                    if found_column:
                        # Convert to numeric, turn errors (text) into NaN
                        numeric_series = pd.to_numeric(df[found_column], errors='coerce')

                        # Get max value found in that column
                        max_val = numeric_series.max()

                        if pd.notna(max_val):
                            # Calculate value in Grams
                            val_in_grams = max_val * multiplier

                            print(f"{file:<35} | {found_column:<20} | {max_val:<10.2f} | {unit_label:<5} | {val_in_grams:.2f}")

                            cumulative_total_grams += val_in_grams
                            files_processed_count += 1
                        else:
                            print(f"{file:<35} | {found_column:<20} | {'No Data':<10} | {'-':<5} | 0.00")

                except Exception as e:
                    print(f"Error reading {file}: {e}")

    # --- Final Output ---
    print("-" * 105)
    print(f"\nProcessing Complete.")
    print(f"Total files processed: {files_processed_count}")
    print(f"TOTAL CUMULATIVE EMISSIONS: {cumulative_total_grams:.2f} grams")

if __name__ == "__main__":
    find_and_sum_emissions_in_grams(".")
