"""Read a SwiftComp `.sc.k` and an OpenSG `.out` and compare every block both print, entry by entry.

Taken from the OpenSG-AI study cte_msg/benchmark_swiftcomp (its compare.py), cut down to what the test
test_swiftcomp_thermal.py needs: the reader, the pairing of blocks by kind, the plan of comparisons and the
metric. Numpy only.

The metric. Each entry is judged on its own scale against TOL = 1e-6. Both programs print 8 significant digits,
so equal results differ by about 1e-7.
- A matrix entry is judged on sqrt(|Cii Cjj|) of OpenSG's matrix. Where a diagonal entry is zero the floor is 1e-6
  of the largest entry. The plate 6x6 is judged block by block (A, B, D) by the same rule, because each block's
  diagonal sets its own scale.
- A listed number (engineering constant, CTE) is judged on its own size, with the floor 1e-6 of the largest number
  of the same unit in the list (moduli, Poisson ratios, CTEs).
- A thermal stress resultant f_k is judged on its own size, with the floor 1e-4 sqrt(Kkk W), K OpenSG's stiffness
  of the model and W = f . K^-1 f. No f_k of a thermal strain of that energy can exceed sqrt(Kkk W). So the
  moments of a symmetric section, round-off near 1e-13, do not count.

Pairing rules.
- SwiftComp prints the plate and beam thermal stress resultants with the sign opposite to OpenSG's. They are judged
  against -OpenSG. The solid CTEs carry one sign in both programs.
- A Timoshenko beam: SwiftComp prints only F1T M1T M2T M3T. F2T F3T get the verdict "not printed by SwiftComp".
  Its classical 4x4 is compared with OpenSG's Euler-Bernoulli run of the same yaml (the twin) when one is given,
  else with rows and columns 1 4 5 6 of OpenSG's Timoshenko compliance (its inverse for the stiffness).
- A Reissner-Mindlin plate: SwiftComp's thermoelastic file holds the 6x6 only. OpenSG's 8x8 is compared on its
  A B D part, and its rows 7-8 (transverse shear) and Q1T Q2T get "not printed by SwiftComp".
- A plate of 2-node line elements: SwiftComp integrates them with one point, so its D block is the midpoint value.
  The A and B blocks are judged. The D block and the compliance get ONE_POINT, and the caller asserts them as
  numbers.
"""
import re
import struct

assert struct.calcsize("P") == 8
import numpy as np  # noqa: E402

TOL = 1.0e-6
NUM = r"[-+]?(?:(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?|NaN|nan|Infinity|inf)"
RX_NUM = re.compile("^" + NUM + "$")
RX_SEP = re.compile(r"^[-=*_ ]+$")
RX_PAIR = re.compile(r"^([^=]*?[A-Za-z][^=]*?)\s*=\s*(" + NUM + ")$")
RX_ITEM = re.compile(r"^(.*?[A-Za-z]\S*)\s+(" + NUM + r"(?:\s+" + NUM + r")*)$")
RX_SKIP = re.compile(r"^(?:OpenSG\b|Time taken)")           # OpenSG's header line and timing line
CLASSICAL = [0, 3, 4, 5]          # extension, torsion and the two bendings among the Timoshenko 6x6 rows
AGREE = "agree"
FLIP = "agree (SwiftComp sign = -OpenSG)"
ONE_POINT = "expected difference: SwiftComp one-point rule on 2-node elements"
NOT_SC = "not printed by SwiftComp"
NOT_OSG = "not printed by OpenSG"
UNITS = (("nu", "ratio"), ("eta", "ratio"), ("alpha", "strain"), ("gamma", "strain"), ("kappa", "curvature"),
         ("e", "modulus"), ("g", "modulus"), ("n", "force"), ("q", "force"), ("f", "force"), ("m", "moment"))


def fnum(s):
    """In: a number as either program prints it (D exponents too).  Out: the float."""
    return float(s.replace("D", "E").replace("d", "e"))


# ---------------------------------------------------------------- reading
def _item(title, values):
    return {"title": " ".join(title.split()), "rows": [], "pairs": [], "values": values}


def parse_text(text):
    """In: the text of a result file of either program.  Out: its blocks in file order.

    Each block is a dict with its title and its data: M (a square matrix), rows (numeric rows that make no square
    matrix), pairs [(label, value)] (`label = number` lines) or values (the numbers of a one-line item). A title is
    the line above a ---- or ==== line. A blank line ends a block that holds data. A `label = number` line outside a
    block is a one-line item. OpenSG's header line and its timing line are skipped."""
    L = [s.strip() for s in text.replace("\r", "").split("\n")]
    blocks, cur = [], None
    for i, s in enumerate(L):
        if not s:
            if cur is not None and (cur["rows"] or cur["pairs"]):
                cur = None
            continue
        if RX_SEP.match(s):
            continue
        tok = s.split()
        if all(RX_NUM.match(t) for t in tok):
            if cur is not None and not cur["pairs"] and (not cur["rows"] or len(tok) == len(cur["rows"][0])):
                cur["rows"].append([fnum(t) for t in tok])
            else:
                cur = None
            continue
        if RX_SKIP.match(s):
            cur = None
            continue
        m = RX_PAIR.match(s)
        if m:
            if cur is not None and not cur["rows"]:
                cur["pairs"].append((m.group(1).strip(), fnum(m.group(2))))
            else:
                blocks.append(_item(m.group(1), [fnum(m.group(2))]))
                cur = None
            continue
        nxt = L[i + 1] if i + 1 < len(L) else ""
        if nxt and RX_SEP.match(nxt):
            cur = _item(s.rstrip("= "), [])
            blocks.append(cur)
            continue
        cur = None
        m = RX_ITEM.match(s)
        if m:
            blocks.append(_item(m.group(1), [fnum(t) for t in m.group(2).split()]))
        else:                                       # text with a number inside, the principal axes angle
            blocks.append(_item(s.split(" by ")[0] if " rotated " in s else s,
                                [fnum(t) for t in tok if RX_NUM.match(t)]))
    for b in blocks:
        r = b["rows"]
        if len(r) >= 2 and all(len(x) == len(r) for x in r):
            b["M"] = np.array(r)
    return blocks


def parse(path):
    """In: a result file of either program.  Out: its blocks (parse_text)."""
    with open(path, errors="replace") as f:
        return parse_text(f.read())


def kind_of(b):
    """In: a parsed block.  Out: the kind the blocks of the two programs are paired by, its title when no rule
    names it."""
    t = b["title"].lower()
    if "M" in b:
        n = b["M"].shape[0]
        if "mass" in t:
            return "mass matrix %dx%d" % (n, n)
        for word, keys in (("compliance", ("compliance", "flexibility")), ("stiffness", ("stiffness",))):
            if any(k in t for k in keys):
                return ("Timoshenko " if "timoshenko" in t else "") + "%s %dx%d" % (word, n, n)
    elif b["pairs"]:
        if "engineering constants" in t:
            return "engineering constants"
        if "thermal" in t and ("coefficient" in t or "expansion" in t):
            return "CTEs"
        if "thermal" in t and "resultant" in t:
            return "thermal stress resultants"
        if "thermal" in t and "strain" in t:
            return "thermal strains"
    return b["title"]


def by_kind(blocks):
    """In: parsed blocks.  Out: {kind: block}, the first block of each kind."""
    d = {}
    for b in blocks:
        d.setdefault(kind_of(b), b)
    return d


# ---------------------------------------------------------------- what is compared
def thermal_floor(O, labels):
    """In: OpenSG's blocks by kind, the labels of the compared thermal stress resultants.  Out: the floor of each,
    1e-4 sqrt(Kkk W), or None when OpenSG's file lacks the stiffness."""
    f_pairs = O["thermal stress resultants"]["pairs"]
    n = len(f_pairs)
    K = next((O[k]["M"] for k in ("stiffness %dx%d" % (n, n), "Timoshenko stiffness %dx%d" % (n, n)) if k in O), None)
    if K is None:
        return None
    f = np.array([v for _, v in f_pairs])
    W = abs(float(f @ np.linalg.solve(K, f)))
    row = {lab: k for k, (lab, _) in enumerate(f_pairs)}
    return np.array([1e-4 * np.sqrt(abs(K[row[lab], row[lab]]) * W) for lab in labels])


def plan(macro, sub, O, S, twin=None):
    """In: the macro model ("3D" solid, "2D" plate, "1D" beam), the submodel (0 classical, 1 refined), OpenSG's and
    SwiftComp's blocks by kind, OpenSG's Euler-Bernoulli twin (name, blocks by kind) or None.

    Out: the comparisons. Each is a dict: name, o and s (arrays or None), labels (of a list, else None), sign (the
    one SwiftComp's numbers carry against OpenSG's), ok and sk (the kinds of the two files it covers), role
    (stiffness or compliance), floor (of a list's scales, or None for the floor per unit), fixed (a verdict given
    without judging, for numbers one program does not print) and only (the entries such a block holds)."""
    comps = []

    def mat(src, k):
        return src[k]["M"] if k in src else None

    def add(name, o, s, ok=(), sk=(), labels=None, sign=1.0, role=None, fixed=None, only=None):
        comps.append({"name": name, "o": o, "s": s, "ok": set(ok), "sk": set(sk), "labels": labels,
                      "sign": sign, "role": role, "floor": None, "fixed": fixed, "only": only})
        return comps[-1]

    def matrix(name, kind, role=None):
        add(name, mat(O, kind), mat(S, kind), [kind] if kind in O else [], [kind] if kind in S else [], role=role)

    def listed(name, kind, sign=1.0):
        ob, sb = O.get(kind), S.get(kind)
        od, sd = dict(ob["pairs"]) if ob else {}, dict(sb["pairs"]) if sb else {}
        only_o = only_s = []
        if ob and sb:
            labs = [lab for lab, _ in ob["pairs"] if lab in sd]
            only_o = [lab for lab, _ in ob["pairs"] if lab not in sd]
            only_s = [lab for lab, _ in sb["pairs"] if lab not in od]
        else:
            labs = [lab for lab, _ in (ob or sb)["pairs"]] if (ob or sb) else []
        c = add(name, np.array([od[lab] for lab in labs]) if ob and labs else None,
                np.array([sd[lab] for lab in labs]) if sb and labs else None,
                [kind] if ob else [], [kind] if sb else [], labels=labs, sign=sign)
        if kind == "thermal stress resultants" and ob and labs:
            c["floor"] = thermal_floor(O, labs)
        if only_o:
            add("%s, %s" % (name, " ".join(only_o)), np.array([od[lab] for lab in only_o]), None,
                labels=only_o, fixed=NOT_SC)
        if only_s:
            add("%s, %s" % (name, " ".join(only_s)), None, np.array([sd[lab] for lab in only_s]),
                labels=only_s, fixed=NOT_OSG)
        return c

    if macro == "3D":
        matrix("stiffness 6x6", "stiffness 6x6")
        matrix("compliance 6x6", "compliance 6x6")
        listed("engineering constants", "engineering constants")
        listed("effective CTEs", "CTEs")
    elif macro == "2D":
        k8 = mat(O, "stiffness 8x8")
        coupled = k8 is not None and bool((np.abs(k8[:6, 6:]) > 1e-9 * np.sqrt(np.outer(
            np.abs(np.diag(k8))[:6], np.abs(np.diag(k8))[6:]))).any())
        for word in ("stiffness", "compliance"):
            w6, w8 = word + " 6x6", word + " 8x8"
            o6, o8, s6, s8 = mat(O, w6), mat(O, w8), mat(S, w6), mat(S, w8)
            how = ""
            if o6 is None and o8 is not None:
                how = " (A B D)"
                o6 = o8[:6, :6]
                if word == "compliance" and coupled:          # the 8x8 couples A B D with the shear
                    how, o6 = " (inverse of OpenSG's A B D)", np.linalg.inv(k8[:6, :6])
            if s6 is None and s8 is not None:
                s6 = s8[:6, :6]
            add("plate %s 6x6%s" % (word, how), o6, s6, [k for k in (w6, w8) if k in O],
                [k for k in (w6, w8) if k in S], role=word)
            if o8 is not None and s8 is not None:
                add("Reissner-Mindlin %s 8x8" % word, o8, s8, [w8], [w8], role=word)
            elif o8 is not None:                        # SwiftComp's file holds the 6x6 only
                shear = np.zeros(o8.shape, bool)
                shear[6:, :] = shear[:, 6:] = True
                add("Reissner-Mindlin %s 8x8, shear rows 7-8" % word, o8, None, fixed=NOT_SC, only=shear)
        listed("thermal stress resultants", "thermal stress resultants", sign=-1.0)
        matrix("mass matrix 6x6", "mass matrix 6x6")
    else:
        if sub == 1:
            matrix("Timoshenko stiffness 6x6", "Timoshenko stiffness 6x6")
            matrix("Timoshenko compliance 6x6", "Timoshenko compliance 6x6")
        tc = mat(O, "Timoshenko compliance 6x6")
        for word in ("stiffness", "compliance"):
            k = word + " 4x4"
            if sub == 1 and k not in O and k in S and twin is not None and k in twin[1]:
                add("classical %s 4x4 (OpenSG: %s)" % (word, twin[0]), twin[1][k]["M"], S[k]["M"], [], [k])
            elif sub == 1 and k not in O and k in S and tc is not None:
                c4 = tc[np.ix_(CLASSICAL, CLASSICAL)]
                add("classical %s 4x4 (from OpenSG's Timoshenko)" % word,
                    c4 if word == "compliance" else np.linalg.inv(c4), S[k]["M"], ["Timoshenko compliance 6x6"], [k])
            else:
                matrix("classical %s 4x4" % word, k)
        matrix("mass matrix 6x6", "mass matrix 6x6")
        listed("thermal stress resultants", "thermal stress resultants", sign=-1.0)
    used = set().union(*[c["ok"] | c["sk"] for c in comps]) if comps else set()
    for k, ob in O.items():                         # any further kind both print
        sb = S.get(k)
        if sb is None or k in used:
            continue
        if "M" in ob and "M" in sb and ob["M"].shape == sb["M"].shape:
            matrix(k, k)
        elif ob["pairs"] and sb["pairs"]:
            listed(k, k)
    return comps


# ---------------------------------------------------------------- judging
def unit_group(label):
    """In: the label of a listed number.  Out: the group of labels of one unit, whose largest entry sets the floor."""
    s = label.lstrip("0123456789").lower()
    for pre, g in UNITS:
        if s.startswith(pre):
            return g
    return label


def scale_of(o, labels=None, floor=None):
    """In: an OpenSG array (a square matrix, or a list with its labels), the floor of a list (None: per unit).
    Out: the scale of each entry (module docstring)."""
    a = np.abs(o)
    if o.ndim == 2:
        dg = np.abs(np.diag(o))
        ok = dg > 1e-12 * dg.max()
        mfloor = max(1e-6 * float(a.max()), 1e-300)
        return np.where(np.outer(ok, ok), np.sqrt(np.outer(dg, dg)), mfloor)
    if floor is not None:
        return np.maximum(np.maximum(a, floor), 1e-300)
    groups = [unit_group(lab) for lab in labels] if labels else ["all"] * len(o)
    big = {g: max(float(a[k]) for k in range(len(o)) if groups[k] == g) for g in set(groups)}
    return np.array([max(float(a[k]), 1e-6 * big[groups[k]], 1e-300) for k in range(len(o))])


def verdict(o, s, sign, sc, mask):
    """In: both arrays, the sign SwiftComp's numbers carry against OpenSG's, the scales, the entries to judge.
    Out: the verdict of those entries."""
    if (np.abs(s - sign * o)[mask] / sc[mask] <= TOL).all():
        return AGREE if sign > 0 else FLIP
    if (np.abs(s + sign * o)[mask] / sc[mask] <= TOL).all():
        return "DIFFER: opposite sign throughout" if sign > 0 else "DIFFER: SwiftComp sign = +OpenSG, expected -OpenSG"
    return "DIFFER"


def judged(c, one_point):
    """In: a comparison, whether the one-point rule applies (a plate SG of 2-node line elements).
    Out: [(name, verdict, largest difference or None)], one item per judged part: the A and B blocks and the D block
    of a one-point plate stiffness, the whole block otherwise."""
    o, s = c["o"], c["s"]
    ref = o if o is not None else s
    if c["fixed"]:
        return [(c["name"], c["fixed"], None)]
    parts = [(c["name"], np.ones(ref.shape, bool))]
    if one_point and c["role"] == "stiffness" and ref.ndim == 2 and ref.shape[0] >= 6:
        dm = np.zeros(ref.shape, bool)
        dm[3:6, 3:6] = True
        parts = [(c["name"] + ", A and B blocks", ~dm), (c["name"] + ", D block", dm)]
    if o is None or s is None:
        return [(n, "missing in %s" % ("OpenSG" if o is None else "SwiftComp"), None) for n, _ in parts]
    if o.shape != s.shape:
        return [(n, "DIFFER: shapes %s and %s" % (o.shape, s.shape), None) for n, _ in parts]
    sc = scale_of(o, c["labels"], c["floor"])
    d = np.abs(s - c["sign"] * o) / sc
    out = []
    for n, m in parts:
        v = verdict(o, s, c["sign"], sc, m)
        if one_point and v.startswith("DIFFER") and (n.endswith("D block") or c["role"] == "compliance"):
            v = ONE_POINT
        out.append((n, v, float(d[m].max())))
    return out


def compare_blocks(macro, sub, oblocks, sblocks, twin=None, one_point=False):
    """In: the macro model and submodel, OpenSG's and SwiftComp's parsed blocks, OpenSG's Euler-Bernoulli twin
    (name, parsed blocks) or None, whether the one-point rule applies.

    Out: (results, unpaired SwiftComp titles, unpaired OpenSG titles). results is [(name, verdict, largest
    difference or None)] for every comparison. An unpaired title is a block of one file that no comparison with
    numbers on both sides covers."""
    O, S = by_kind(oblocks), by_kind(sblocks)
    tw = (twin[0], by_kind(twin[1])) if twin is not None else None
    comps = plan(macro, sub, O, S, tw)
    results = []
    for c in comps:
        if c["o"] is None and c["s"] is None:
            continue
        results.extend(judged(c, one_point))
    both = [c for c in comps if c["o"] is not None and c["s"] is not None]
    k_o = set().union(*[c["ok"] for c in both]) if both else set()
    k_s = set().union(*[c["sk"] for c in both]) if both else set()
    only_s = [b["title"] for b in sblocks if kind_of(b) not in k_s]
    only_o = [b["title"] for b in oblocks if kind_of(b) not in k_o]
    return results, only_s, only_o


# ---------------------------------------------------------------- conduction (SwiftComp analysis 2)
# Added for test_swiftcomp_conduction.py. The functions above are unchanged.
COND_K = "The Effective Stiffness Matrix"        # SwiftComp's title of the conductivity in a conduction run
COND_R = "The Effective Compliance Matrix"       # and of its inverse, the resistivity


def conduction_k(text):
    """In: the text of a SwiftComp `.sc.k` of a conduction run (analysis 2) of the 3D model.
    Out: (K, R), the 3x3 effective conductivity and the 3x3 effective resistivity SwiftComp prints.
    Raises ValueError with one line when the text holds no such pair (blank, a 6x6 of an elastic run, an error).

    The layout, from the SwiftComp 2.0 source (Problem.f03, MyReadWrite.f03):
    - analysis 2 sets nstr_Hom = nmodel (Problem.f03:420-423), so the 3D model has a 3x3 law.
    - HomogenizationOutput writes Deff = (Dee + Dhe^T V0) / omega, made symmetric, under "The Effective Stiffness
      Matrix" (Problem.f03:1745-1748), then its inverse under "The Effective Compliance Matrix" (Problem.f03:1752-1756),
      and no engineering constants for analysis 2 (Problem.f03:1759).
    - WriteReal2D writes the title, a line of 44 dashes and one row per line (MyReadWrite.f03:748-755) in the format
      (1X, nES20.7E3) (MyReadWrite.f03:777 with FMT_REAL = 'ES20.7E3' at :83): 8 significant digits and a 3-digit
      exponent, 3.2500000E+000.
    The blocks are read with parse_text, so a CR LF file reads like an LF file."""
    blocks = parse_text(text)
    got = {}
    for b in blocks:
        if b["title"] in (COND_K, COND_R) and b["title"] not in got:
            got[b["title"]] = b.get("M")
    for title in (COND_K, COND_R):
        M = got.get(title)
        if M is None:
            seen = "; ".join(b["title"] for b in blocks[:4]) or "no block"
            raise ValueError("no 3x3 under %r (seen: %s)" % (title, seen))
        if M.shape != (3, 3):
            raise ValueError("%r is %dx%d, not the 3x3 of a conduction run" % (title, M.shape[0], M.shape[1]))
        if not np.all(np.isfinite(M)):
            raise ValueError("%r holds a number that is not finite" % title)
    return got[COND_K], got[COND_R]


def es20_7e3(x):
    """In: a float.  Out: it as SwiftComp's ES20.7E3 writes it, 20 characters wide (3.2500000E+000)."""
    m, e = ("%.7E" % x).split("E")
    return ("%sE%+04d" % (m, int(e))).rjust(20)


def conduction_k_text(k, r):
    """In: a 3x3 conductivity and a 3x3 resistivity.  Out: the two blocks in the layout conduction_k reads (CR LF, as
    SwiftComp writes on Windows): the title, 44 dashes, the rows in (1X, 3ES20.7E3), a blank line."""
    out = []
    for title, M in ((COND_K, k), (COND_R, r)):
        out += [" " + title, " " + "-" * 44] + [" " + "".join(es20_7e3(v) for v in row) for row in M] + [""]
    return "\r\n".join(out) + "\r\n"


def compare_conduction(k_osg, k_sc, r_sc):
    """In: OpenSG's 3x3 conductivity, SwiftComp's conductivity and resistivity.
    Out: [(name, verdict, largest difference)] for the conductivity and for the resistivity against the inverse of
    OpenSG's conductivity. Each entry on sqrt(|Cii Cjj|) of OpenSG's matrix (scale_of), against TOL."""
    out = []
    for name, o, s in (("conductivity 3x3", np.asarray(k_osg, float), np.asarray(k_sc, float)),
                       ("resistivity 3x3", np.linalg.inv(np.asarray(k_osg, float)), np.asarray(r_sc, float))):
        d = np.abs(s - o) / scale_of(o)
        out.append((name, AGREE if d.max() <= TOL else "DIFFER", float(d.max())))
    return out
