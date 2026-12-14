# References

## Citing OpenSG

A. Bagla, W. Yu and E. Camarena, "OpenSG: An Open-Source Multiscale Constitutive Modeling Code for Composite
Structures and Materials", *Proceedings of the American Society for Composites, 38th Technical Conference*, 2023.
doi: [10.12783/asc38/36715](https://doi.org/10.12783/asc38/36715). The software entry is `CITATION.cff` in the
repository.

The finite-element core `fe_jax` (`src/fe_jax`) is by Keith Ballard (Air Force Research Laboratory), the core of
[fea-in-jax](https://github.com/KeithBallard/fea-in-jax). Distribution Statement A, approved for public release,
distribution is unlimited, case AFRL-2025-4644.

## Theory papers

(ref-yumsg)=
**Yu, MSG.** W. Yu, *Mechanics of Structure Genome*, the MSG textbook (final version of 2024). Cited as "Yu, MSG"
with section, equation and book page in {doc}`theory/index`.

(ref-yuhodges2004)=
**Yu and Hodges 2004.** W. Yu and D. H. Hodges, nonlinear Reissner-Mindlin shell, *Journal of Applied Mechanics*
71, 2004. The drilling rotation is not an independent variable.

(ref-yu2003)=
**Yu, Hodges and Volovoi 2003.** W. Yu, D. H. Hodges and V. V. Volovoi, "Asymptotically accurate 3-D recovery from
Reissner-like composite plate finite elements", *Computers and Structures* 81, 2003, 439-454. The two-step shell
dehomogenization.

(ref-yu2016)=
**Yu 2016.** W. Yu, "A unified theory for constitutive modeling of composites", *Journal of Mechanics of Materials and
Structures* 11(4), 2016, 379-411. The Mechanics of Structure Genome.

(ref-yu2002)=
**Yu, Hodges and Volovoi 2002.** W. Yu, D. H. Hodges and V. V. Volovoi, "Asymptotic construction of Reissner-like
composite plate theory with accurate strain recovery", *International Journal of Solids and Structures* 39, 2002,
5185-5203. The refined (Reissner-Mindlin) plate law of a layup.

(ref-kolee2017)=
**Ko, Lee and Bathe 2017.** Y. Ko, P.-S. Lee and K.-J. Bathe, "A new MITC4+ shell element", *Computers and Structures*
182, 2017, 404-418. The 4-node surface element.

(ref-leeleebathe2014)=
**Lee, Lee and Bathe 2014.** Y. Lee, P.-S. Lee and K.-J. Bathe, "The MITC3+ shell element and its performance",
*Computers and Structures* 138, 2014, 12-23. The 3-node surface element.

(ref-bucalem1993)=
**Bucalem and Bathe 1993.** M. L. Bucalem and K.-J. Bathe, "Higher-order MITC general shell elements",
*International Journal for Numerical Methods in Engineering* 36, 1993, 3729-3754. The MITC9 tying of the 8- and
9-node surface elements.

(ref-kimbathe2009)=
**Kim and Bathe 2009.** D.-N. Kim and K.-J. Bathe, "A triangular six-node shell element", *Computers and Structures*
87, 2009, 1451-1460. The 6-node triangle (MITC6).

(ref-chapelle2011)=
**Chapelle and Bathe 2011.** D. Chapelle and K.-J. Bathe, *The Finite Element Analysis of Shells: Fundamentals*, 2nd
ed., Springer, 2011. Locking and the MITC tying principle.

The papers are kept with the rebuild records in `M:\20261212_OpenSG_homo_rebuild\papers` (Purdue MSG group share).

(ref-swiftcomp)=
**SwiftComp 2.1 manual.** W. Yu, *SwiftComp manual*, AnalySwift. The reference code of the percent errors on the
{doc}`verification` page and in the tutorials.

## Sources of the numbers in this documentation

(ref-rebuild-records)=
The design decisions are dated entries of the rebuild record `SPEC.md` (written "SPEC UPDATE n" in these pages).
The numbers come from the agent reports of the rebuild, `work/<agent>/README.md` of
`M:\20261212_OpenSG_homo_rebuild`, each with the script that made it. The reports cited are:

| report | what it holds |
|---|---|
| `work/K/README.md` | the direct KKT solve against a dense solve on 10 SGs |
| `work/S1/README.md` | why PARDISO failed on the Lagrange rows with default settings, and the fix |
| `work/ST/README.md` | the stage timing markers and the solve in the units of the SG size |
| `work/SV2/README.md` | the iterative solver defaults (cg_amg) |
| `work/OJ2/README.md` | the wall junction links of the line route and PARDISO with the link rows |
| `work/M9/README.md` | MITC9 on the 8-node quad, the triangle choice |
| `work/EN/README.md` | the conda environment `opensg_2_3` |
| `work/DC/README.md` | dehomogenization against SwiftComp local analysis |
