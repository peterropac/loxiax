# Acknowledgements and references

## nemaktis

loxiax owes its scope and much of its physics to
[nemaktis](https://nemaktis.readthedocs.io) (MIT licence), the polarised-optical-microscopy
simulator for liquid crystals by Guilhem Poy and Slobodan Žumer, whose diffractive
transfer-matrix backend is by Andrej Petelin and Alex Vasile. loxiax's set of methods (Jones
calculus, diffractive transfer matrices, beam propagation and ray tracing, side by side) and
its microscope model (Köhler illumination, objective aperture and focus, colour images) follow
nemaktis.
loxiax is an independent implementation in JAX: it contains no nemaktis or dtmm code. If you
use loxiax's beam propagation, ray tracing or microscope, please also cite the nemaktis
papers [Poy2019, Poy2020].

## Citing the methods

When you publish results computed with loxiax, please cite the papers behind the methods you
used, in addition to loxiax itself (`CITATION.cff` in the repository):

| loxiax | cite |
|---|---|
| Jones calculus (`JonesScan`, `JonesTree`, `JonesAssociative`) | [Jones1941] |
| analytic twisted nematic (`TwistedNematic`, `CLC`, `method="analytic"`) | [Gooch1975] |
| `Berreman` | [Berreman1972] |
| `DTMM` | [Petelin-dtmm] |
| `BPM` | [Poy2020] |
| `RayTracer` | [Poy2019] |
| `Microscope` | [Poy2019, Poy2020] |
| colour images (`lx.color`, `Micrograph.rgb`) | [CIE-observers] |

## References

**Polarisation optics and liquid crystals**

- [Jones1941] R. C. Jones, "A new calculus for the treatment of optical systems. I.
  Description and discussion of the calculus", *J. Opt. Soc. Am.* **31**, 488-493 (1941).
  [doi:10.1364/JOSA.31.000488](https://doi.org/10.1364/JOSA.31.000488)
- [Hecht2017] E. Hecht, *Optics*, 5th ed. (Pearson, 2017). Sign and handedness conventions
  (see `CONVENTIONS.md`), as in Wikipedia's "Jones calculus" article.
- [Gooch1975] C. H. Gooch and H. A. Tarry, "The optical properties of twisted nematic liquid
  crystal structures with twist angles ≤90 degrees", *J. Phys. D: Appl. Phys.* **8**,
  1575-1584 (1975). [doi:10.1088/0022-3727/8/13/020](https://doi.org/10.1088/0022-3727/8/13/020)
- [Yeh2010] P. Yeh and C. Gu, *Optics of Liquid Crystal Displays*, 2nd ed. (Wiley, 2010).
  Effective transverse dielectric tensor and extended Jones matrices (`core.dielectric`).

**Solvers**

- [Berreman1972] D. W. Berreman, "Optics in stratified and anisotropic media: 4×4-matrix
  formulation", *J. Opt. Soc. Am.* **62**, 502-510 (1972).
  [doi:10.1364/JOSA.62.000502](https://doi.org/10.1364/JOSA.62.000502)
- [Petelin-dtmm] A. Petelin, *dtmm: diffractive transfer matrix method* (software, MIT
  licence), version 0.6.1 (2020). [doi:10.5281/zenodo.4266242](https://doi.org/10.5281/zenodo.4266242)
- [Poy2020] G. Poy and S. Žumer, "Physics-based multistep beam propagation in inhomogeneous
  birefringent media", *Opt. Express* **28**, 24327-24342 (2020).
  [doi:10.1364/OE.400984](https://doi.org/10.1364/OE.400984)
- [Poy2019] G. Poy and S. Žumer, "Ray-based optical visualisation of complex birefringent
  structures including energy transport", *Soft Matter* **15**, 3659-3670 (2019).
  [doi:10.1039/C8SM02448K](https://doi.org/10.1039/C8SM02448K)
- [Goodman2017] J. W. Goodman, *Introduction to Fourier Optics*, 4th ed. (W. H. Freeman,
  2017). Angular-spectrum propagation and imaging through a finite aperture
  (`core.diffraction`, DTMM, the microscope's objective).
- [Crank1947] J. Crank and P. Nicolson, "A practical method for numerical evaluation of
  solutions of partial differential equations of the heat-conduction type", *Math. Proc.
  Camb. Phil. Soc.* **43**, 50-67 (1947).
  [doi:10.1017/S0305004100023197](https://doi.org/10.1017/S0305004100023197)
- [Saad1986] Y. Saad and M. H. Schultz, "GMRES: a generalized minimal residual algorithm for
  solving nonsymmetric linear systems", *SIAM J. Sci. Stat. Comput.* **7**, 856-869 (1986).
  [doi:10.1137/0907058](https://doi.org/10.1137/0907058)
- [Blelloch1990] G. E. Blelloch, "Prefix sums and their applications", Technical Report
  CMU-CS-90-190, Carnegie Mellon University (1990). Parallel prefix products
  (`JonesAssociative`, `core.propagate.partial_products`).
- [Catmull1974] E. Catmull and R. Rom, "A class of local interpolating splines", in
  *Computer Aided Geometric Design*, R. E. Barnhill and R. F. Riesenfeld, eds. (Academic
  Press, 1974), pp. 317-326. Smooth interpolation of the tensor field in the ray tracer.

**Microscopy**

- [Kohler1893] A. Köhler, "Ein neues Beleuchtungsverfahren für mikrophotographische Zwecke",
  *Z. wiss. Mikrosk.* **10**, 433-440 (1893). Köhler illumination (`Microscope`).

**Colour**

- [CIE-observers] ISO/CIE 11664-1:2019, *Colorimetry — Part 1: CIE standard colorimetric
  observers*. The CIE 1931 2° and CIE 1964 10° colour-matching functions in
  `loxiax/data/` (values as distributed by colour-science).
- [CIE-illuminants] ISO/CIE 11664-2:2022, *Colorimetry — Part 2: CIE standard illuminants*
  (D65 and A).
- [Wyman2013] C. Wyman, P.-P. Sloan and P. Shirley, "Simple analytic approximations to the
  CIE XYZ color matching functions", *J. Comput. Graph. Tech.* **2**(2), 1-11 (2013).
  [jcgt.org/published/0002/02/01](https://jcgt.org/published/0002/02/01/)
  (`observer="wyman2013"`).
- [Lam1985] K. M. Lam, *Metamerism and colour constancy*, PhD thesis, University of Bradford
  (1985). The Bradford chromatic adaptation transform.
- [CIE159] CIE 159:2004, *A colour appearance model for colour management systems:
  CIECAM02* (CAT02).
- [Li2017] C. Li, Z. Li, Z. Wang, Y. Xu, M. R. Luo, G. Cui, M. Melgosa, M. H. Brill and
  M. Pointer, "Comprehensive color solutions: CAM16, CAT16, and CAM16-UCS", *Color Res.
  Appl.* **42**, 703-718 (2017). [doi:10.1002/col.22131](https://doi.org/10.1002/col.22131)
  (CAT16).
- [sRGB] IEC 61966-2-1:1999, *Multimedia systems and equipment — Colour measurement and
  management — Part 2-1: Default RGB colour space — sRGB*.
- [P3] SMPTE EG 432-1:2010, *Digital Source Processing — Color Processing for D-Cinema*
  (P3 primaries; Display P3 uses them with the D65 white point and the sRGB curve).
- [BT2020] ITU-R Recommendation BT.2020, *Parameter values for ultra-high definition
  television systems for production and international programme exchange*.

**Software**

- [JAX] J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, C. Leary, D. Maclaurin,
  G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne and Q. Zhang, *JAX: composable
  transformations of Python+NumPy programs* (2018). [github.com/jax-ml/jax](https://github.com/jax-ml/jax)
- [colour-science] Colour Developers, *Colour: colour science for Python* (BSD-3-Clause).
  [colour-science.org](https://www.colour-science.org). Optional interop
  (`lx.color.from_colour`, `to_colour`) and the source of the tabulated CIE data.
