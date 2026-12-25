#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "python_api.h"

namespace py = pybind11;

PYBIND11_MODULE(_cdfci, m) {
    m.doc() = "Python bindings for CDFCI";

    py::class_<EnergyCorrectionResult>(m, "EnergyCorrectionResult")
        .def_readonly("estimator", &EnergyCorrectionResult::estimator)
        .def_readonly("iteration", &EnergyCorrectionResult::iteration)
        .def_readonly("variational_energy", &EnergyCorrectionResult::variational_energy)
        .def_readonly("internal_correction", &EnergyCorrectionResult::internal_correction)
        .def_readonly("external_correction", &EnergyCorrectionResult::external_correction)
        .def_readonly("corrected_energy", &EnergyCorrectionResult::corrected_energy)
        .def_readonly("internal_residual_norm", &EnergyCorrectionResult::internal_residual_norm)
        .def_readonly("stored_residual_norm", &EnergyCorrectionResult::stored_residual_norm)
        .def_readonly("internal_valid", &EnergyCorrectionResult::internal_valid)
        .def_readonly("external_valid", &EnergyCorrectionResult::external_valid)
        .def_readonly("valid", &EnergyCorrectionResult::valid)
        .def_readonly("status", &EnergyCorrectionResult::status)
        .def_readonly("compressed_z", &EnergyCorrectionResult::compressed_z)
        .def_readonly("diagonal_evaluations", &EnergyCorrectionResult::diagonal_evaluations)
        .def_readonly("seconds", &EnergyCorrectionResult::seconds);

    py::class_<StateResult>(m, "StateResult")
        .def_readonly("energy", &StateResult::energy)
        .def_readonly("residual", &StateResult::residual)
        .def_readonly("spin_squared", &StateResult::spin_squared)
        .def_readonly("excitation_ev", &StateResult::excitation_ev)
        .def_readonly("multiplicity", &StateResult::multiplicity)
        .def_readonly("cluster_id", &StateResult::cluster_id)
        .def_readonly("cluster_size", &StateResult::cluster_size)
        .def_readonly("assignment", &StateResult::assignment)
        .def_readonly("sector", &StateResult::sector)
        .def_readonly("irrep", &StateResult::irrep)
        .def_readonly("local_index", &StateResult::local_index)
        .def_readonly("converged", &StateResult::converged);

    py::class_<SectorResult>(m, "SectorResult")
        .def_readonly("sector", &SectorResult::sector)
        .def_readonly("irrep", &SectorResult::irrep)
        .def_readonly("energies", &SectorResult::energies)
        .def_readonly("residuals", &SectorResult::residuals)
        .def_readonly("spin_squared", &SectorResult::spin_squared)
        .def_readonly("spin_seconds", &SectorResult::spin_seconds)
        .def_readonly("working_states", &SectorResult::working_states)
        .def_readonly("residual_threshold", &SectorResult::residual_threshold)
        .def_readonly("converged", &SectorResult::converged)
        .def_readonly("iterations", &SectorResult::iterations)
        .def_readonly("hamiltonian_columns", &SectorResult::hamiltonian_columns)
        .def_readonly("initialization_seconds", &SectorResult::initialization_seconds)
        .def_readonly("solve_seconds", &SectorResult::solve_seconds)
        .def_readonly("x_size", &SectorResult::x_size)
        .def_readonly("z_size", &SectorResult::z_size);

    py::class_<Result>(m, "CDFCIResult")
        .def(py::init<>())
        .def_readonly("energy", &Result::energy)
        .def_readonly("state_energies", &Result::state_energies)
        .def_readonly("state_residuals", &Result::state_residuals)
        .def_readonly("state_spin_squared", &Result::state_spin_squared)
        .def_readonly("spin_seconds", &Result::spin_seconds)
        .def_readonly("residual_threshold", &Result::residual_threshold)
        .def_readonly("states", &Result::states)
        .def_readonly("sectors", &Result::sectors)
        .def_readonly("sector_setup_seconds", &Result::sector_setup_seconds)
        .def_readonly("iterations", &Result::iterations)
        .def_readonly("energy_history", &Result::energy_history)
        .def_readonly("hamiltonian_columns", &Result::hamiltonian_columns)
        .def_readonly("hamiltonian_columns_history", &Result::hamiltonian_columns_history)
        .def_readonly("energy_correction", &Result::energy_correction)
        .def_readonly("energy_correction_history", &Result::energy_correction_history)
        .def_readonly("energy_correction_seconds", &Result::energy_correction_seconds)
        .def_readonly("energy_correction_evaluations", &Result::energy_correction_evaluations)
        .def_readonly("converged", &Result::converged);

    py::class_<CDFCIDriverFacade>(m, "CDFCI")
        .def(py::init<const std::string &>(), py::arg("fcidump_path"))
        .def("set_num_iterations", &CDFCIDriverFacade::set_num_iterations, py::arg("n"))
        .def("set_report_interval", &CDFCIDriverFacade::set_report_interval, py::arg("n"))
        .def("set_max_memory", &CDFCIDriverFacade::set_max_memory, py::arg("gb"))
        .def("set_max_load_factor", &CDFCIDriverFacade::set_max_load_factor, py::arg("x"))
        .def("run", &CDFCIDriverFacade::run, py::call_guard<py::gil_scoped_release>()); // GIL release

        m.def("run_cdfci_json",
            &CDFCIRunnerFacade::run_cdfci_json,
            py::arg("option_json"),
            py::call_guard<py::gil_scoped_release>());

        m.def("run_xcdfci_json",
            &CDFCIRunnerFacade::run_xcdfci_json,
            py::arg("option_json"),
            py::call_guard<py::gil_scoped_release>());

        m.def("run_cdfci_rhf_integrals_json",
            &CDFCIRunnerFacade::run_cdfci_rhf_integrals_json,
            py::arg("option_json"),
            py::arg("h1e_flat"),
            py::arg("eri_flat"),
            py::arg("norb"),
            py::arg("nelec"),
            py::arg("core_energy"),
            py::arg("ms2") = 0,
            py::call_guard<py::gil_scoped_release>());

        m.def("run_optorbfci_json",
            &CDFCIRunnerFacade::run_optorbfci_json,
            py::arg("option_json"),
            py::call_guard<py::gil_scoped_release>());

        m.def("tools_frozen_orbital_json",
            &CDFCIRunnerFacade::tools_frozen_orbital_json,
            py::arg("option_json"),
            py::call_guard<py::gil_scoped_release>());

        m.def("tools_symmetry_connection_json",
            &CDFCIRunnerFacade::tools_symmetry_connection_json,
            py::arg("option_json"),
            py::call_guard<py::gil_scoped_release>());
}
