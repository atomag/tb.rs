
import re

def parse_file(filename):
    with open(filename, 'r') as f:
        data = f.read()

    # Find LX array
    match = re.search(r'const LX: \[\[usize; (\d+)\]; 3\] = \[(.*?)\];', data, re.DOTALL)
    if match:
        declared_size = int(match.group(1))
        content = match.group(2)

        # Remove all comments and whitespace
        content = re.sub(r'//.*?\n', '', content)
        content = re.sub(r'\s+', '', content)

        # Count elements in each row
        rows = content.split('],[')
        if len(rows) == 3:
            counts = []
            for row in rows:
                row = row.strip('[]')
                elements = list(filter(None, row.split(',')))
                counts.append(len(elements))

            print(f"{filename}:")
            print(f"  Declared row size: {declared_size}")
            print(f"  Actual row sizes: {counts}")

            # Check consistency
            all_ok = True
            for i, count in enumerate(counts):
                if count != declared_size:
                    print(f"  ERROR: Row {i} has {count} elements but should have {declared_size}")
                    all_ok = False

            if all_ok:
                print("  All rows match declared size")
            return all_ok

    print(f"Could not find LX array in {filename}")
    return False

# Check all three files
all_ok = True
for file in ['crates/tblite/src/integral/kinetic.rs', 'crates/tblite/src/integral/nuclear.rs', 'crates/tblite/src/integral/overlap.rs']:
    if not parse_file(file):
        all_ok = False
    print()

print("Overall status:", "OK" if all_ok else "ERROR")
