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

    # Safety check: Don't move a file onto itself
    if [ "$src_file" == "$dest_file" ]; then
        return
    fi

    if [ -e "$dest_file" ]; then
        # Conflict detected: Generate timestamp
        local timestamp=$(date +"_ts-%d-%m.%H-%M")
        local extension="${filename##*.}"
        local base="${filename%.*}"
        local new_filename="${base}${timestamp}.${extension}"
        local new_dest_file="$dest_dir/$new_filename"

        echo "    [RESOLVED] Conflict for '$filename'. Renaming to '$new_filename'"
        mv "$src_file" "$new_dest_file"
    else
        mv "$src_file" "$dest_file"
    fi
}

# Generic function to organize files by "prof" pattern
organize_content() {
    local source_path="$1"
    local target_root="$2"
    local extension="$3"

    # Check if source directory exists
    if [ ! -d "$source_path" ]; then return; fi

    # Count files to process
    local count=$(find "$source_path" -maxdepth 1 -name "*.$extension" | wc -l)

    if [ "$count" -gt 0 ]; then
        # Define subfolders
        local dir_profiles="$target_root/profiles"
        local dir_results="$target_root/results"

        # Create subfolders
        mkdir -p "$dir_profiles"
        mkdir -p "$dir_results"

        # Process files
        for file in "$source_path"/*.$extension; do
            local filename=$(basename "$file")

            # Check for "prof" string in filename
            if [[ "$filename" == *"prof"* ]]; then
                move_with_resolution "$file" "$dir_profiles"
            else
                move_with_resolution "$file" "$dir_results"
            fi
        done
        echo "  -> Organized $count .$extension files from $(basename "$source_path") into $(basename "$target_root")/{profiles,results}"
    fi
}

# Iterate over every directory inside src/
for dir in "$SRC_DIR"/*/; do
    # Strip trailing slash
    dir=${dir%/}
    dirname=$(basename "$dir")

    # Skip if not a directory
    if [ ! -d "$dir" ]; then continue; fi

    # Skip special folders
    if [[ "$dirname" == "__pycache__" || "$dirname" == "venv" || "$dirname" == "datasets" ]]; then continue; fi

    echo "Scanning: $dirname"

    # ==========================================
    # 1. HANDLE CSV FILES
    # ==========================================
    # A. Move loose CSVs from src/DIR -> src/DIR/csvs/{profiles,results}
    organize_content "$dir" "$dir/csvs" "csv"

    # B. Organize existing CSVs inside src/DIR/csvs -> src/DIR/csvs/{profiles,results}
    if [ -d "$dir/csvs" ]; then
        organize_content "$dir/csvs" "$dir/csvs" "csv"
    fi

    # ==========================================
    # 2. HANDLE PNG FILES (Diagrams)
    # ==========================================
    target_diagram_dir="$DIAGRAMS_ROOT/$dirname"

    # Ensure the target diagram directory exists
    if [ ! -d "$target_diagram_dir" ]; then
        mkdir -p "$target_diagram_dir"
    fi

    # A. Move loose PNGs from src/DIR -> diagrams/DIR/{profiles,results}
    organize_content "$dir" "$target_diagram_dir" "png"

    # B. Organize existing PNGs inside diagrams/DIR -> diagrams/DIR/{profiles,results}
    organize_content "$target_diagram_dir" "$target_diagram_dir" "png"

    echo ""
done

echo "Organization complete."
