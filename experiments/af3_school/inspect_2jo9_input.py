import json
from pathlib import Path

base = Path.home() / "bishe"
data = json.loads((base / "inputs/asc25_candidate/processed/37aa_2JO9.json").read_text())
protein = data["sequences"][0]["protein"]
print("input sequence:", protein["sequence"])
print("templates:", len(protein["templates"]))
for i, template in enumerate(protein["templates"]):
    print(i, "keys:", list(template))
    print("  path:", template.get("mmcifPath"))
    print("  query indices:", template.get("queryIndices"))
    print("  template indices:", template.get("templateIndices"))
    print("  mmcif prefix:", template.get("mmcif", "")[:200])

for label, path in (
    ("native", base / "references/2JO9.cif"),
    ("official", base / "outputs/official_v3_37aa_2jo9_msa/37aa_2jo9/seed-1_sample-0/model.cif"),
    ("xfold", base / "outputs/xfold_cpu_recycle11_2jo9_msa_t2/37aa_2jo9/seed-1_sample-0/model.cif"),
):
    lines = path.read_text().splitlines()
    print(label, "entity sequence fields:")
    for i, line in enumerate(lines):
        if line.startswith("_entity_poly.pdbx_seq_one_letter_code"):
            print(" ", line, "next:", lines[i + 1 : i + 4])
