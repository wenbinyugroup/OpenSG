# Theory

These pages give the formulation OpenSG implements, in the symbols of W. Yu, *Mechanics of Structure Genome*
(the MSG textbook, cited as "Yu, MSG" with chapter, section, equation and book page), and next to each formula the
function that computes it (`file:function` in `src/opensg`). Where the code goes beyond the book (the drilling rows
and the MITC tying of the shell walls, the wall junction links, the units of the solve) the source is the paper or
the dated design record (SPEC UPDATE n, {ref}`rebuild records <ref-rebuild-records>`).

```{toctree}
:maxdepth: 2

formulation
refined
constraints
thermal
shell
units_solvers
```
