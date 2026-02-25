
def print_row2(filename):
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

    # Parse elements
    elements = []
    element_str = ''
    for char in row2_data:
        if char.isdigit():
            element_str += char
        elif char == ',':
            if element_str:
                elements.append(int(element_str))
                element_str = ''

    if element_str:
        elements.append(int(element_str))

    print(f"\n=== {filename} ===")
    for i, el in enumerate(elements):
        print(f"{i:2}: {el}")
    print(f"Total: {len(elements)} elements")

print_row2("crates/tblite/src/integral/kinetic.rs")
print_row2("crates/tblite/src/integral/nuclear.rs")
print_row2("crates/tblite/src/integral/overlap.rs")
