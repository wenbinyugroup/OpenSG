"""input_reference.py -- writes docs/reference/input.md from the yaml key table sg_utilities.YAML_KEYS.

argv:  optional output file, default docs/reference/input.md next to this script
"""
import os
import struct
import sys

assert struct.calcsize("P") == 8

from opensg.sg_utilities import CRITERIA_NAMES, YAML_KEYS  # noqa: E402

HEAD = """# Input reference

One SG is one yaml file. The reader is `sg_utilities.read_sg`. It checks the file once against the key table
`sg_utilities.YAML_KEYS` (this page is generated from the same table by `docs/scripts/input_reference.py`): a value
of the wrong type or outside the allowed values raises `InputError` with the key, the value found and what is
allowed. A key the table does not hold is read past with a warning that names it and the closest known key.

The mesh blocks (`nodes`, `cells`, `elements`, `orientation`, `mat_id`) are read by a byte scanner without the yaml
parser (`sg_utilities._mesh_rows`), the rest by PyYAML. Every number is read as float64.

## Units

OpenSG has no unit system of its own. Give every length in one unit and every modulus in one unit (for example m
and Pa, or mm and MPa). The law comes back in the same units. Inside the solve the lengths are divided by the SG
size and the moduli by the nearest power of 2 to the largest modulus, then the law is scaled back
(`sg_constitutive.unit_scale`, `sg_constitutive.scale_back`, {doc}`../theory/units_solvers`).

In the tables, allowed `a|b` means one of the values, `lo..hi` a closed range, `n|m values` the count of a list,
followed by the range of each value. Default `required`: the check refuses the block without the key.
"""

# block: (title, text before the table)
BLOCKS = {
    "top": ("Top-level keys", "The SG dimension of `msg: solid` decides the element tables (`sg_mesh.build_batches`): "
            "1-D line elements, 2-D triangles and quadrilaterals, 3-D tetrahedra and hexahedra. Beam (`n_model: 1`): "
            "a 2-D SG lies in the `(x2, x3)` plane, a 3-D SG has the beam axis along the third column. Plate: the "
            "thickness along the last column."),
    "material": ("Material block", "One entry of `materials`. `type` 0 reads `E` and `nu` (G = E / (2 (1 + nu))), "
                 "1 reads `engineering` or `elastic`, 2 reads `C`. The list form gives `name` and `elastic`. A block "
                 "with `conductivity` alone and no elastic keys runs the conduction alone. An SG whose materials "
                 "give `cte` or `conductivity` must be periodic in every macro direction."),
    "elastic": ("elastic block of a material", "Three values each are E1 E2 E3, G12 G13 G23, nu12 nu13 nu23."),
    "strength": ("strength and strain_limit blocks of a material",
                 "Stresses in `strength`, strains in `strain_limit`. Isotropic: `Xt Xc S`. Orthotropic and "
                 "anisotropic: `Xt Yt Zt Xc Yc Zc S23 S13 S12`. Compressive strengths are positive."),
    "sets": ("sets block", "Instead of `mat_id`: one element set per material, by material name or by position."),
    "set": ("One element set", ""),
    "section": ("One section", "`msg: shell`: `elementSet` and `layup`. A `msg: solid` file with `sections` and "
                "`elements` but no `cells` and no `orientation` is a 1-D layup SG (`sg_utilities._read_plate_1d`): "
                "one 5-node line element per ply, each section `elementSet`, `material`, `angle`, `thickness`."),
    "sg": ("sg block of a 1-D layup SG", ""),
    "dehom": ("dehom block", "Read by `sg_dehom.read_dehom`. Without `table`, a file `<base>_loads.txt` next to the "
              "yaml is read when it exists (`sg_dehom.LOAD_FILE`)."),
    "case": ("One load case (dehom and failure)", "`values` holds one number per macro strain of the model: "
             "4 Euler-Bernoulli, 6 Timoshenko, 6 classical plate, 8 Reissner-Mindlin, 6 solid."),
    "failure": ("failure block", "Read by `sg_failure.msg_failure`. Without `cases` and `table` the dehom cases "
                "are used. The criteria: " + ", ".join("`%s`" % c for c in CRITERIA_NAMES) + " (the first five "
                "for isotropic materials)."),
    "envelope": ("envelope block of the failure block", ""),
    "nonlinear": ("nonlinear block", "Read by `sg_nonlinear.nonlinear_block` for `msg: solid`, `n_model: 1`, "
                  "`refined: 0` on a 2-D SG only."),
}

TAIL = """
## Routes of msg: shell

| mesh | `n_model: 1` | `n_model: 3` |
|---|---|---|
| line elements of 3 to 5 nodes | beam cross-section | solid SG periodic in its plane |
| surface elements of 3, 4, 6, 8 or 9 nodes | 3-D segment periodic along its axis, or aperiodic (tapered, or `aperiodic: 1`) | solid SG periodic along x1, x2, x3 |

`n_model: 2` with a shell mesh is refused. 2-node line elements are refused (`sg_mesh.line_order`).

## Load file

`sg_dehom.read_load_table` reads plain text: text after `#` is a comment, blank lines are skipped, the first other
line is the header, then one line per load case. Columns are separated by blanks.

```text
# case kind and the values of the model, then the optional columns
case  kind    F1      M1    M2    M3
1     force   1000.0  10.0  20.0  30.0
2     strain  1e-4    0     0     0
```

| column | meaning |
|---|---|
| `case` | load case id, first column |
| `kind` | `strain` or `force`, second column |
| any other name | the values, in the order of the model strains |
| `d1_1` to `d1_6`, `d2_1` to `d2_6` | x1 and x2 derivatives of the refined plate strains |
| `dT` | uniform temperature change from the reference temperature |
| `g1 g2 g3` | macro temperature gradient dT/dy1 dT/dy2 dT/dy3 (all three) |

Numbers are parsed by Python `float()`, which rounds every decimal string correctly: a value written with 17
significant digits reads back bit for bit.

## Environment variables

See {doc}`../installation`: `JAX_COMPILATION_CACHE_DIR`, `OPENSG_SLAB_BYTES`, `JAX_PLATFORMS`.
"""


def _cell(text):
    """Markdown table entry.

    Parameters
    ----------
    text : str
        Entry text.

    Returns
    -------
    str
        The text with | escaped, "" shown as a dash.
    """
    return text.replace("|", "\\|") if text else "-"


def render():
    """The input reference page.

    Returns
    -------
    str
        Markdown text of docs/reference/input.md.
    """
    out = [HEAD]
    for block, (title, text) in BLOCKS.items():
        out.append("## %s\n" % title)
        if text:
            out.append(text + "\n")
        out.append("| key | type | default | units | allowed | meaning |\n|---|---|---|---|---|---|")
        for row in YAML_KEYS:
            if row[0] == block:
                out.append("| `%s` | %s | %s | %s | %s | %s |" % ((row[1],) + tuple(_cell(t) for t in row[2:])))
        out.append("")
    return "\n".join(out) + TAIL


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                                 "reference", "input.md")
    with open(target, "w") as f:
        f.write(render())
    print("wrote", os.path.abspath(target))
