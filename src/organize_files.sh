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

# Function to handle move with conflict resolution
move_with_resolution() {
    local src_file="$1"
    local dest_dir="$2"
    local filename=$(basename "$src_file")
    local dest_file="$dest_dir/$filename"

    if [ -e "$dest_file" ]; then
        # Conflict detected: Generate timestamp
        # Format: _ts-DD-MM.HH-MM
        local timestamp=$(date +"_ts-%d-%m.%H-%M")

        # Extract extension and base name
        local extension="${filename##*.}"
        local base="${filename%.*}"

        # New filename
        local new_filename="${base}${timestamp}.${extension}"
        local new_dest_file="$dest_dir/$new_filename"

        echo "  [RESOLVED] Conflict for '$filename'. Renaming to '$new_filename'"
        mv "$src_file" "$new_dest_file"
    else
        # No conflict, just move
        mv "$src_file" "$dest_file"
    fi
}

# Iterate over every directory inside src/
for dir in "$SRC_DIR"/*/; do
    # Strip trailing slash
    dir=${dir%/}
    dirname=$(basename "$dir")

    # Skip if not a directory (just safety)
    if [ ! -d "$dir" ]; then continue; fi

    # Skip special folders
    if [[ "$dirname" == "__pycache__" || "$dirname" == "venv" || "$dirname" == "datasets" ]]; then continue; fi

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

        for file in "$dir"/*.csv; do
            move_with_resolution "$file" "$target_csv_dir"
        done
        echo "  -> Processed $count_csv CSVs into $dirname/csvs/"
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

        for file in "$dir"/*.png; do
            move_with_resolution "$file" "$target_diagram_dir"
        done

        echo "  -> Processed $count_png PNGs into diagrams/$dirname/"
    fi

    echo ""
done

echo "Organization complete."
