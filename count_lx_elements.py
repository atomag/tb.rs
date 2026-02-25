
import re

def count_lx_elements(file_path):
    with open(file_path, 'r') as f:
        content = f.read()

    # Extract LX array content
    start = content.find("const LX: [[usize; 84]; 3] = [")
    if start == -1:
        print(f"Could not find LX array in {file_path}")
        return

    end = content.find("];", start) + 2
    lx = content[start:end]

    # Remove all whitespace and comments
    lx = re.sub(r'//.*?\n', '', lx)
    lx = re.sub(r'\s+', '', lx)

    # Split into individual rows
    try:
        data_part = lx.split('=')[1].rstrip(';')
        rows = data_part[1:-1].split('],[')
        for i, row in enumerate(rows):
            elements = row.split(',')
            # Filter out any empty strings that result from leading/trailing commas
            elements = [e for e in elements if e]
            print(f"{file_path} row {i}: {len(elements)} elements")
    except Exception as e:
        print(f"Error parsing LX array in {file_path}: {e}")
        print(f"lx content after processing: {repr(lx)}")

# Check all three files
for file in ['/Users/boyu/code/ctb.rs/crates/tblite/src/integral/kinetic.rs',
             '/Users/boyu/code/ctb.rs/crates/tblite/src/integral/nuclear.rs',
             '/Users/boyu/code/ctb.rs/crates/tblite/src/integral/overlap.rs']:
    count_lx_elements(file)
    print()
