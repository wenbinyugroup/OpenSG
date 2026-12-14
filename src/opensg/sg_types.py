"""sg_types.py -- the SG and the homogenization result as typed objects.

key:        SG field or Result key (str)
value:      value of a Result key (object)
name, doc:  Result key and the type, shape and meaning of its value (str)
"""
from dataclasses import dataclass, field

import numpy as np

REFERENCE_DEFAULT = 0.0     # wall reference plane: 0 OML (default), 0.5 mid-surface, 1 IML, any value in between


@dataclass(eq=False)
class SG:
    """One SG as read_sg, layup_sg or a boundary face builds it.

    Attributes
    ----------
    msg : str
        "solid" or "shell".
    nodes : numpy.ndarray, shape (n_node, d)
        Node coordinates, d = 3 for a shell SG, the yaml width for a solid SG, x3 in column 0 for a layup SG.
    cells : list of list of int
        0-based node numbers of each element, n_elem lists of n_en (mixed element types allowed).
    materials : dict or list of dict
        Solid: {material id: block}. Shell: the yaml material table.
    header : dict
        Top-level scalar keys of the yaml (msg n_model refined aperiodic omega reference analysis dim solver).
    dim : int or None
        SG dimension n_sg of a solid SG (1, 2, 3), None for a shell SG.
    mat_id : numpy.ndarray, shape (n_elem,) or None
        1-based material id per element of a solid SG.
    orientation : numpy.ndarray, shape (n_elem, 9) or None
        Element frames as the yaml writes them, rows of the 3 x 3 frame.
    sections : list of dict or None
        Shell sections, each {elementSet, layup (n_ply, 3)}.
    sets : dict or None
        Shell element sets {"element": [{name, labels}]}.
    """
    msg: str = "solid"
    nodes: np.ndarray = None
    cells: list = None
    materials: object = None
    header: dict = field(default_factory=dict)
    dim: int = None
    mat_id: np.ndarray = None
    orientation: np.ndarray = None
    sections: list = None
    sets: dict = None

    def __getitem__(self, key):
        """Field by name, as sg["cells"].

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        object
            The field value.

        Raises
        ------
        KeyError
            key is not a field of SG.
        """
        if key not in self.__dataclass_fields__:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key):
        """True when key is a field of SG and its value is not None.

        Parameters
        ----------
        key : str
            Field name.

        Returns
        -------
        bool
            The field is set.
        """
        return key in self.__dataclass_fields__ and getattr(self, key) is not None

    def get(self, key, default=None):
        """Field by name, default when it is None or not a field.

        Parameters
        ----------
        key : str
            Field name.
        default : object
            Value returned when the field is None or not a field.

        Returns
        -------
        object
            The field value or default.
        """
        value = getattr(self, key, None) if key in self.__dataclass_fields__ else None
        return default if value is None else value

    @property
    def n_model(self):
        """Macro model of the yaml, 1 beam, 2 plate, 3 solid, None when not given."""
        return self.header.get("n_model")

    @property
    def refined(self):
        """0 classical, 1 refined, None when not given."""
        return self.header.get("refined")

    @property
    def aperiodic(self):
        """1 when the yaml asks for the boundary route of an aperiodic SG, else 0 (int)."""
        return int(self.header.get("aperiodic", 0) or 0)

    @property
    def omega(self):
        """SG measure the yaml gives, None when not given."""
        return self.header.get("omega")

    @property
    def reference(self):
        """Shell wall reference plane, 0 OML (default) .. 1 IML (float)."""
        return float(self.header.get("reference", REFERENCE_DEFAULT))

    @property
    def solver(self):
        """Solver key of the yaml, default "auto" (str)."""
        return str(self.header.get("solver", "auto")).strip()


def _key(name, doc):
    """Read-only property of one Result key.

    Parameters
    ----------
    name : str
        Key.
    doc : str
        Type, shape and meaning of the value.

    Returns
    -------
    property
        result.name = result.get(name), None when the key is not set.
    """
    return property(lambda self: self.get(name), doc=doc)


class Result(dict):
    """Result of msg_homo, homo_solid and homo_shell: a dict (result["const_law"]) with typed read access.

    Only the keys a run sets are present, in the order they were set. Every key reads also as an attribute
    (result.const_law), None when the run did not set it.

    Attributes
    ----------
    const_law : numpy.ndarray, shape (n_h, n_h)
        Effective law: beam 4 x 4 or 6 x 6, plate 6 x 6 or 8 x 8, solid 6 x 6.
    V0 : numpy.ndarray, shape (n_dof, n_e) or None
        Zeroth-order fluctuation per unit macro strain, None for the conductivity alone.
    V1 : numpy.ndarray, shape (n_dof, n_l) or None
        First-order fluctuation of the refined model, None for the classical one.
    periodicity : dict
        {axis: {name, decision, lo, hi, ...}}, the periodicity report of each macro direction pair.
    mass : dict
        Mass law of sg_constitutive.mass_law.
    cte_eff : numpy.ndarray, shape (6,) or None
        Effective CTE of the solid model.
    beta_eff : numpy.ndarray, shape (6,) or None
        Effective thermal stress per unit temperature of the solid model.
    thermal : dict or None
        Thermal law of the beam and plate models (sg_constitutive.thermal_const_law).
    k_eff : numpy.ndarray, shape (3, 3) or None
        Effective conductivity.
    drill : dict or None
        Drilling multipliers of a surface shell beam (mu0, mu1 per input node, units L and E of the solve).
    """
    KEYS = ("const_law", "V0", "V1", "periodicity", "mass", "cte_eff", "beta_eff", "thermal", "k_eff", "drill")

    const_law = _key("const_law", "numpy.ndarray, shape (n_h, n_h): effective law")
    V0 = _key("V0", "numpy.ndarray, shape (n_dof, n_e) or None: zeroth-order fluctuation")
    V1 = _key("V1", "numpy.ndarray, shape (n_dof, n_l) or None: first-order fluctuation")
    periodicity = _key("periodicity", "dict: periodicity report of each macro direction pair")
    mass = _key("mass", "dict: mass law")
    cte_eff = _key("cte_eff", "numpy.ndarray, shape (6,) or None: effective CTE")
    beta_eff = _key("beta_eff", "numpy.ndarray, shape (6,) or None: effective thermal stress per unit temperature")
    thermal = _key("thermal", "dict or None: thermal law of the beam and plate models")
    k_eff = _key("k_eff", "numpy.ndarray, shape (3, 3) or None: effective conductivity")

    def __init__(self, *args, **kwargs):
        """Result of a dict or keywords, every key checked as __setitem__ checks it.

        Parameters
        ----------
        *args : dict, optional
            Keys and values.
        **kwargs : object
            Keys and values.
        """
        super().__init__()
        self.update(*args, **kwargs)

    def __setitem__(self, key, value):
        """Set one key of Result.KEYS.

        Parameters
        ----------
        key : str
            One of Result.KEYS.
        value : object
            New value.

        Raises
        ------
        KeyError
            key is not one of Result.KEYS.
        """
        if key not in self.KEYS:
            raise KeyError("%r is not a key of Result" % key)
        dict.__setitem__(self, key, value)

    def update(self, *args, **kwargs):
        """Set several keys, as dict.update, each through __setitem__.

        Parameters
        ----------
        *args : dict, optional
            Keys and values.
        **kwargs : object
            Keys and values.
        """
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def to_dict(self):
        """Plain dict of the keys set.

        Returns
        -------
        dict
            {key: value} in the order the keys were set.
        """
        return dict(self)
