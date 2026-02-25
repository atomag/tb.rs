
def count_row2(filename):
    with open(filename, 'r') as f:
        data = f.read()

    # Find start of LX array
    lx_start = data.find("const LX: [[usize; 84]; 3] = [")
    if lx_start == -1:
        print(f"Could not find LX in {filename}")
        return

    # Find row 2 start (third occurrence of "[")
    row2_start = -1
    bracket_count = 0
    for i, char in enumerate(data[lx_start:]):
        if char == "[":
            bracket_count += 1
            if bracket_count == 3:
                row2_start = lx_start + i
                break

    if row2_start == -1:
        print(f"Could not find row 2 in {filename}")
        return

    # Find row 2 end (next occurrence of "],")
    row2_end = data.find("],", row2_start)

    row2_data = data[row2_start:row2_end]

    # Count elements
    elements = 0
    for char in row2_data:
        if char == ",":
            elements += 1
    # Add 1 for the last element without trailing comma
    elements += 1

    print(f"{filename}: {elements} elements in row 2")

count_row2("crates/tblite/src/integral/kinetic.rs")
count_row2("crates/tblite/src/integral/nuclear.rs")
count_row2("crates/tblite/src/integral/overlap.rs")
