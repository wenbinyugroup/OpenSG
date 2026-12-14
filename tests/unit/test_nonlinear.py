"""Tests of sg_nonlinear: geometric nonlinearity (Green-Lagrange strain, S = C E) of the classical beam on a 2-D
cross-section SG, Newton-Raphson at given macro strains.

DATA:  the yaml SGs of tests/solid/yaml (beam prism quad4 r0, beam isorect quad9, plate RHC tri3 r0 for the refusal)
"""
import struct
assert struct.calcsize("P") == 8

import os                                         # noqa: E402

import numpy as np                                # noqa: E402
import pytest                                     # noqa: E402

import jax                                        # noqa: E402
jax.config.update("jax_enable_x64", True)

from opensg.sg_homo import homo_solid             # noqa: E402
from opensg.sg_nonlinear import homo_nonlinear, msg_nonlinear, nonlinear_block    # noqa: E402
from opensg.sg_utilities import read_sg           # noqa: E402

YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solid", "yaml")
BEAM = "get_beam_props_from_solid/beam_prism_quad4_r0/f1c_prism_sec_n1_r0_v211.yaml"
BEAM9 = "get_beam_props_from_solid/beam_isorect_quad9_r1/isorect.yaml"
PLATE = "get_plate_props_from_solid/plate_rhc_tri3_r0/RHC_SW_2UC_45.yaml"
E_Y, NU, B, H = 70e9, 0.3, 0.1, 0.04            # the beam prism: isotropic, 0.1 x 0.04 rectangle


def _sg(rel):
    return read_sg(os.path.join(YAML, rel))


@pytest.mark.parametrize("rel", [BEAM, BEAM9])
def test_zero_state_gives_the_linear_law(rel):
    """The first Newton step from zero state: tangent law = homo_solid classical beam law of the same SG to 1e-12."""
    g = homo_nonlinear(_sg(rel), np.zeros(4), solver="direct")
    lin = homo_solid(_sg(rel), 1, 0, "direct")["const_law"]
    assert g["converged"] and g["history"] == [(1, 0, 0.0)]
    assert np.max(np.abs(g["C_T"] - lin)) <= 1e-12 * np.max(np.abs(lin))


def test_load_steps_converge_quadratically():
    """Beam prism at [0.02 0.01 0.005 -0.004] in 2 load steps: the residual falls quadratically."""
    g = homo_nonlinear(_sg(BEAM), [0.02, 0.01, 0.005, -0.004], n_steps=2, tol=1e-12, solver="direct")
    assert g["converged"] and len(g["steps"]) == 2
    for k in (1, 2):
        r = [rel for s, _, rel in g["history"] if s == k]
        assert r[-1] < 1e-12 and len(r) <= 4
        assert r[1] < 0.1 * r[0] ** 2
    assert len(g["state"]) == 1 and g["state"][0]["S"].shape[-1] == 6


@pytest.mark.parametrize("eps", [1e-3, 2e-2])
def test_beam_extension_closed_forms(eps):
    """Isotropic section under extension (the geo_non closed forms of S = C E): F1, EA_T and the trapeze term of GJ_T
    on the quad4 prism."""
    g = homo_nonlinear(_sg(BEAM), [eps, 0, 0, 0], solver="direct")
    E11 = eps + eps ** 2 / 2
    lt2 = 1 - 2 * NU * E11
    EA = E_Y * B * H
    Ip = B * H ** 3 / 12 + H * B ** 3 / 12
    assert g["F"][0] == pytest.approx(EA * (eps + 1.5 * eps ** 2 + 0.5 * eps ** 3), rel=1e-9)
    assert g["C_T"][0, 0] == pytest.approx(EA * (1 + 3 * eps + 1.5 * eps ** 2), rel=1e-10)
    assert g["C_T"][1, 1] == pytest.approx(lt2 ** 2 * g["C_lin"][1, 1] + E_Y * E11 * lt2 * Ip, rel=1e-10)


@pytest.mark.parametrize("eps", [1e-3, 2e-2])
def test_beam_bending_closed_forms_quad9(eps):
    """Isotropic isorect on 2 quad9 elements under extension: EI2_T and EI3_T = E I lt2 (1 + 3 eps + 3/2 eps^2)
    (geo_non closed form).  The quadratic elements hold the anticlastic fluctuation exactly."""
    sg = _sg(BEAM9)
    y = np.array(sg["nodes"], float)[:, :2]
    b, h = np.ptp(y[:, 0]), np.ptp(y[:, 1])
    E = float(sg["materials"][1]["E"])
    g = homo_nonlinear(sg, [eps, 0, 0, 0], solver="direct")
    E11 = eps + eps ** 2 / 2
    grow = (1 - 2 * float(sg["materials"][1]["nu"]) * E11) * (1 + 3 * eps + 1.5 * eps ** 2)
    assert g["C_T"][2, 2] == pytest.approx(E * b * h ** 3 / 12 * grow, rel=1e-9)
    assert g["C_T"][3, 3] == pytest.approx(E * h * b ** 3 / 12 * grow, rel=1e-9)


def test_tangent_law_is_the_derivative_of_the_resultants():
    """Beam prism at [0.02 0.01 0.005 -0.004]: C_T against central differences of F."""
    sg, e0, h = _sg(BEAM), np.array([0.02, 0.01, 0.005, -0.004]), 1e-6
    C_T = homo_nonlinear(sg, e0, tol=1e-13, solver="direct")["C_T"]
    fd = np.column_stack([(homo_nonlinear(sg, e0 + h * d, tol=1e-13, solver="direct")["F"]
                           - homo_nonlinear(sg, e0 - h * d, tol=1e-13, solver="direct")["F"]) / (2 * h)
                          for d in np.eye(4)])
    assert np.max(np.abs(C_T - fd)) <= 1e-6 * np.max(np.abs(C_T))


def test_yaml_block(tmp_path):
    """msg_nonlinear reads the block nonlinear: of the yaml (strain, steps)."""
    src = open(os.path.join(YAML, BEAM)).read()
    p = tmp_path / "beam_nl.yaml"
    p.write_text(src + "nonlinear:\n  strain: [0.001, 0, 0, 0]   # eps11 k1 k2 k3\n  steps: 2\n")
    assert nonlinear_block(str(p)) == {"strain": [0.001, 0, 0, 0], "steps": 2}
    g = msg_nonlinear(str(p))
    assert g["converged"] and len(g["steps"]) == 2


def test_plate_is_refused(tmp_path):
    """The nonlinear route is the classical beam only: a plate SG is refused with a message."""
    p = tmp_path / "plate_nl.yaml"
    p.write_text(open(os.path.join(YAML, PLATE)).read() + "nonlinear:\n  strain: [0.001, 0, 0, 0, 0, 0]\n")
    with pytest.raises(ValueError, match="classical beam"):
        msg_nonlinear(str(p))
