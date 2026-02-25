with open('crates/tblite/src/integral/kinetic.rs', 'r') as f:
    content = f.read()

# Extract LX array content
start = content.find("const LX: [[usize; 84]; 3] = [")
end = content.find("];", start) + 2
lx = content[start:end]

# Remove all whitespace and comments
import re
lx = re.sub(r'//.*?\n', '', lx)
lx = re.sub(r'\s+', '', lx)

# Split into individual rows
# The format should be: constLX:[[usize;84];3]=[[...],[...],[...]];
# So after = comes [[...],[...],[...]];
data_part = lx.split('=')[1].rstrip(';')

# Extract the three rows
rows = data_part[1:-1].split('],[')
for i, row in enumerate(rows):
    elements = row.split(',')
    print(f"Kinetic row {i}: {len(elements)} elements")

with open('crates/tblite/src/integral/nuclear.rs', 'r') as f:
    content = f.read()

# Extract LX array content
start = content.find("const LX: [[usize; 84]; 3] = [")
end = content.find("];", start) + 2
lx = content[start:end]

# Remove all whitespace and comments
lx = re.sub(r'//.*?\n', '', lx)
lx = re.sub(r'\s+', '', lx)

# Split into individual rows
data_part = lx.split('=')[1].rstrip(';')

# Extract the three rows
rows = data_part[1:-1].split('],[')
for i, row in enumerate(rows):
    elements = row.split(',')
    print(f"Nuclear row {i}: {len(elements)} elements")

