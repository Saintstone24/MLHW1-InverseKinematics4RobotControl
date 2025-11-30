#!/bin/bash

# Determine the absolute path of the script directory (src/)
SRC_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
DIAGRAMS_ROOT="$SRC_DIR/../diagrams"

# Check if diagrams root exists, if not create it
if [ ! -d "$DIAGRAMS_ROOT" ]; then
    echo "Creating root diagrams folder at $DIAGRAMS_ROOT"
    mkdir -p "$DIAGRAMS_ROOT"
fi

echo "Starting organization from: $SRC_DIR"
echo "----------------------------------------"

# Iterate over every directory inside src/
for dir in "$SRC_DIR"/*/; do
    # Strip trailing slash
    dir=${dir%/}
    dirname=$(basename "$dir")

    # Skip if not a directory (just safety)
    if [ ! -d "$dir" ]; then continue; fi

    # Skip special folders if necessary (like __pycache__), purely aesthetic
    if [[ "$dirname" == "__pycache__" || "$dirname" == "venv" || "$dirname" == "datasets"]]; then continue; fi

    echo "Scanning: $dirname"

    # ==========================================
    # 1. HANDLE CSV FILES
    # ==========================================
    # Check for any .csv files in the current folder (maxdepth 1 to avoid recursing)
    count_csv=$(find "$dir" -maxdepth 1 -name "*.csv" | wc -l)

    if [ "$count_csv" -gt 0 ]; then
        target_csv_dir="$dir/csvs"

        # Create csvs folder if missing
        if [ ! -d "$target_csv_dir" ]; then
            mkdir -p "$target_csv_dir"
        fi

        folder_warning_issued=false

        for file in "$dir"/*.csv; do
            filename=$(basename "$file")
            destination="$target_csv_dir/$filename"

            if [ -e "$destination" ]; then
                # File exists: Issue ONE warning for the folder if not done yet
                if [ "$folder_warning_issued" = false ]; then
                    echo "  [WARN] Duplicate CSVs found in '$dirname/csvs'. Skipping duplicates."
                    folder_warning_issued=true
                fi
            else
                # Move file
                mv "$file" "$destination"
            fi
        done
        if [ "$folder_warning_issued" = false ]; then
            echo "  -> Moved $count_csv CSVs to $dirname/csvs/"
        fi
    fi

    # ==========================================
    # 2. HANDLE PNG FILES (Diagrams)
    # ==========================================
    count_png=$(find "$dir" -maxdepth 1 -name "*.png" | wc -l)

    if [ "$count_png" -gt 0 ]; then
        target_diagram_dir="$DIAGRAMS_ROOT/$dirname"

        # Create matching folder in ../diagrams if missing
        if [ ! -d "$target_diagram_dir" ]; then
            mkdir -p "$target_diagram_dir"
            echo "  -> Created new diagram folder: diagrams/$dirname"
        fi

        moved_count=0
        for file in "$dir"/*.png; do
            filename=$(basename "$file")
            destination="$target_diagram_dir/$filename"

            if [ -e "$destination" ]; then
                echo "  [WARN] Image '$filename' already exists in diagrams/$dirname. Skipping."
            else
                mv "$file" "$destination"
                ((moved_count++))
            fi
        done

        if [ "$moved_count" -gt 0 ]; then
            echo "  -> Moved $moved_count PNGs to diagrams/$dirname/"
        fi
    fi

    echo ""
done

echo "Organization complete."
