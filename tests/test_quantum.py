import math

import pytest

from calcsuite import quantum
from calcsuite.expression import CalculatorError
from calcsuite.quantum import QuantumCircuit, bell_state, ghz_state


def test_hadamard_makes_equal_superposition():
    qc = QuantumCircuit(1).h(0)
    assert qc.probabilities() == {"0": 0.5, "1": 0.5}
    assert qc.bloch_vector(0) == pytest.approx((1, 0, 0))


def test_bell_state_is_maximally_entangled():
    qc = bell_state("phi+")
    assert qc.probabilities() == {"00": 0.5, "11": 0.5}
    assert qc.bloch_vector(0) == pytest.approx((0, 0, 0))
    assert qc.purity(0) == pytest.approx(0.5)
    assert qc.entanglement_entropy(0) == pytest.approx(1)
    assert qc.expectation("ZZ") == pytest.approx(1)
    assert bell_state("psi-").expectation("ZZ") == pytest.approx(-1)


def test_qubit_zero_is_leftmost():
    qc = QuantumCircuit(3).x(0)
    assert qc.probabilities() == {"100": 1.0}


def test_multi_qubit_gates():
    qc = QuantumCircuit(3)
    qc.set_state("110").gate("ccx", 0, 1, 2)
    assert qc.probabilities() == {"111": 1.0}
    qc = QuantumCircuit(2).set_state("10").gate("swap", 0, 1)
    assert qc.probabilities() == {"01": 1.0}
    qc = QuantumCircuit(3).set_state("110").gate("cswap", 0, 1, 2)
    assert qc.probabilities() == {"101": 1.0}


def test_rotation_probabilities():
    qc = QuantumCircuit(1).gate("ry", 0, params=[math.pi / 3])
    assert qc.probabilities() == pytest.approx({"0": 0.75, "1": 0.25})


def test_qft_of_basis_state():
    qc = QuantumCircuit(2).set_state("01").qft()
    amps = qc.amplitudes()
    assert amps["00"] == pytest.approx(0.5)
    assert amps["01"] == pytest.approx(0.5j)
    assert amps["10"] == pytest.approx(-0.5)


def test_measurement_collapses_and_sampling_is_correlated():
    qc = ghz_state(3)
    qc.rng.seed(1)
    counts = qc.sample(500)
    assert set(counts) == {"000", "111"}
    result = qc.measure_all()
    assert qc.probabilities() == {result: 1.0}


def test_invalid_circuits():
    with pytest.raises(CalculatorError):
        QuantumCircuit(13)
    with pytest.raises(CalculatorError):
        QuantumCircuit(2).h(2)
    with pytest.raises(CalculatorError):
        QuantumCircuit(2).cx(0, 0)
    with pytest.raises(CalculatorError):
        QuantumCircuit(1).gate("warp", 0)


def test_physics_formulas():
    assert quantum.photon_energy(500)["energy (eV)"] == pytest.approx(2.4797, rel=1e-4)
    line = quantum.hydrogen_transition(3, 2)
    assert line["series"] == "Balmer" and line["region"] == "visible (red)"
    assert line["wavelength (nm)"] == pytest.approx(656.1, rel=1e-3)
    assert quantum.de_broglie("electron", kinetic_energy_ev=100)["wavelength (nm)"] == pytest.approx(0.1226, rel=1e-3)
    assert quantum.hydrogen_level(1)["energy (eV)"] == pytest.approx(-13.6057, rel=1e-5)
    assert 0 < quantum.tunneling(1, 2, 0.5)["transmission"] < 0.05
    assert quantum.blackbody_peak(5778)["peak wavelength (nm)"] == pytest.approx(501.5, rel=1e-3)


def test_quantum_shell():
    shell = quantum.build_shell(seed=0)
    shell.execute("h 0")
    assert shell.execute("cx 0 1") == "(0.7071)|00> + (0.7071)|11>"
    assert "transmission" in shell.execute("tunnel 1 2 0.5")
