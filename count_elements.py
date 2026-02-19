import re

files = [
    "/Users/boyu/code/ctb.rs/crates/mctc/src/data/covalent_full.rs",
    "/Users/boyu/code/ctb.rs/crates/mctc/src/data/en_full.rs",
    "/Users/boyu/code/ctb.rs/crates/mctc/src/data/vdw_full.rs"
]

for file in files:
    with open(file, 'r') as f:
        content = f.read()

    # Find the array definition
    array_match = re.search(r'pub const.*: &\[Real\] = &\[(.*?)\];', content, re.DOTALL)
    if array_match:
        array_content = array_match.group(1)

        # Remove comments and whitespace
        lines = array_content.split('\n')
        cleaned_lines = []
        for line in lines:
            # Remove comments
            line = line.split('//')[0].strip()
            if line:
                cleaned_lines.append(line)

        # Join all lines and count elements
        array_str = ''.join(cleaned_lines)
        elements = array_str.split(',')
        elements = [e.strip() for e in elements if e.strip()]

        print(f"{file.split('/')[-1]}: {len(elements)} elements")
    else:
        print(f"Error: Array not found in {file}")
