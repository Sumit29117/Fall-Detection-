import re, csv, sys, os

IN_FILE = "raw_input.txt"
OUT_FILE = "dataset.csv"

if not os.path.exists(IN_FILE):
    print(f"Error: {IN_FILE} not found. Put your pasted text into {IN_FILE} and run again.")
    sys.exit(1)

text = open(IN_FILE, "r", encoding="utf-8").read().strip()

tokens = [t for t in re.split(r'[\s,]+', text) if t != ""]

if len(tokens) < 4:
    print("Not enough tokens found in input file.")
    sys.exit(1)

num_re = re.compile(r'^-?\d+(\.\d+)?$')
first4 = tokens[:4]
if all(num_re.match(t) for t in first4):
    header = ["ax", "ay", "az", "fall"]
    rest = tokens
else:
    header = [t.lstrip(",").strip() for t in first4]
    rest = tokens[4:]

if len(rest) % 4 != 0:
    print("Warning: token count not a multiple of 4. Dropping incomplete trailing values.")
    rest = rest[: (len(rest)//4)*4]

rows = [rest[i:i+4] for i in range(0, len(rest), 4)]

with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    for r in rows:
        w.writerow(r)

print(f"Wrote {len(rows)} rows to {OUT_FILE}")
print("First 5 rows preview:")
with open(OUT_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        print(line.strip())
        if i >= 5: break
