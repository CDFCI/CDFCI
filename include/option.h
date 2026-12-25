//   ______  _______   _______   ______  __
//  /      ||       \ |   ____| /      ||  |
// |  ,----'|  .--.  ||  |__   |  ,----'|  |
// |  |     |  |  |  ||   __|  |  |     |  |
// |  `----.|  '--'  ||  |     |  `----.|  |
//  \______||_______/ |__|      \______||__|
//
// Coordinate Descent Full Configuration Interaction (CDFCI) package in C++17
// https://github.com/quan-tum/CDFCI
//
// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// All rights reserved.
//
// This source code is licensed under the BSD 3-Clause License found in the
// LICENSE file in the root directory of this source tree.

#ifndef CDFCI_OPTION_H
#define CDFCI_OPTION_H

#include <algorithm>
#include <iostream>
#include <exception>
#include <fstream>
#include "config.h"
#include "lib/json/json.hpp"

using std::string_literals::operator""s;
using Option = nlohmann::json;

Option option_from_file(const std::string file_path)
{
    Option result;
    try
    {
        std::ifstream f(file_path);
        f >> result;
    }
    catch (...)
    {
        throw std::invalid_argument("Can not read the input file " + file_path);
    }
    return result;
}

void option_merge_patch(Option &option, Option &&default_option)
{
    if (option.is_null())
        option = Option();
    default_option.merge_patch(option);
    option = default_option;
}

namespace optutil
{
    inline bool spin_squared_enabled(const Option &opt, bool uhf = false)
    {
        if (!opt.contains("observables")) return false;
        const auto &obs = opt.at("observables");
        if (!obs.is_object() || (obs.contains("spin_squared") && !obs.at("spin_squared").is_boolean()))
            throw std::invalid_argument("observables.spin_squared must be a boolean.");
        if (!obs.value("spin_squared", false)) return false;
        if (opt.at("solver").at("type") == "mpi_cdfci")
            throw std::invalid_argument("observables.spin_squared is not supported by mpi_cdfci.");
        if (uhf)
            throw std::invalid_argument("observables.spin_squared requires common alpha and beta spatial orbitals.");
        return true;
    }

    inline bool symmetry_enabled(const Option &opt)
    {
        if (!opt.contains("symmetry")) return false;
        const auto &sym = opt.at("symmetry");
        if (!sym.is_object() || !sym.contains("enabled") || !sym.at("enabled").is_boolean())
            throw std::invalid_argument("symmetry.enabled must be a boolean.");
        if (!sym.at("enabled").get<bool>()) return false;
        for (const auto key : {"point_group", "orbsym_convention"})
            if (!sym.contains(key) || !sym.at(key).is_string() || sym.at(key).get_ref<const std::string &>().empty())
                throw std::invalid_argument("Missing or invalid symmetry."s + key);
        return true;
    }

    inline std::string initialization(const Option &cfg, bool all_sectors)
    {
        const auto mode = cfg.value("initialization", Option(all_sectors ? "CISD" : "HF"));
        if (mode != "HF" && mode != "CIS" && mode != "CISD")
            throw std::invalid_argument("solver.cdfci.initialization must be HF, CIS or CISD.");
        return mode.get<std::string>();
    }

    inline int initial_determinants(const Option &cfg)
    {
        const auto count = cfg.value("num_initial_determinants", Option(32));
        if (!count.is_number_integer() || count < 1 || count > std::numeric_limits<int>::max())
            throw std::invalid_argument("solver.cdfci.num_initial_determinants must be a positive integer.");
        return count.get<int>();
    }

    inline int working_states(const Option &cfg, int num_target_states, int capacity)
    {
        if (!cfg.is_object()) throw std::invalid_argument("solver.xcdfci must be an object.");
        const Option num_working_states = cfg.value("num_working_states", Option(num_target_states));
        if (num_target_states < 1 || !num_working_states.is_number_integer() || num_working_states < num_target_states || num_working_states > capacity)
            throw std::invalid_argument("solver.xcdfci.num_working_states must be an integer between num_states and "
                                        + std::to_string(capacity));
        return num_working_states.get<int>();
    }

    inline bool search_all_sectors(const Option &solver)
    {
        const auto type = solver.at("type").get<std::string>();
        if (solver.contains("sector_allocation") ||
            (solver.contains(type) && (solver.at(type).contains("sector_allocation") ||
                                      solver.at(type).contains("symmetry_search"))))
            throw std::invalid_argument("Use solver.symmetry_search = all_sectors at the solver level.");
        const auto mode = solver.value("symmetry_search", "off");
        if (mode == "off") return false;
        if (mode != "all_sectors" || (type != "cdfci" && type != "xcdfci"))
            throw std::invalid_argument("solver.symmetry_search supports off or all_sectors (CDFCI/XCDFCI only).");
        if (solver.contains(type))
        {
            const auto &settings = solver.at(type);
            if (settings.value("load_configuration", false) || settings.value("save_configuration", false))
                throw std::invalid_argument("Single-file checkpoints are incompatible with all_sectors.");
        }
        return true;
    }

    // XCDFCI selects physical roots without the extra working columns.
    inline std::vector<int> rdm_states(const Option &opt, int targets, bool all_sectors)
    {
        if (!opt.contains("rdm")) return {};
        if (all_sectors)
            throw std::invalid_argument("XCDFCI RDM is not supported with symmetry_search = all_sectors.");
        const auto &rdm = opt.at("rdm");
        if (!rdm.is_object())
            throw std::invalid_argument("rdm must be an object.");
        for (auto key : {"compute_1RDM", "compute_2RDM", "spin_seperate"})
            if (rdm.contains(key) && !rdm.at(key).is_boolean())
                throw std::invalid_argument("rdm."s + key + " must be a boolean.");
        const auto method = rdm.value("method_2RDM", Option("auto"));
        if (method != "auto" && method != "linear" && method != "square" && method != "two_hole")
            throw std::invalid_argument("rdm.method_2RDM must be auto, linear, square or two_hole.");
        if (!rdm.contains("dump_path") || !rdm.at("dump_path").is_string() ||
            rdm.at("dump_path").get_ref<const std::string &>().empty())
            throw std::invalid_argument("XCDFCI requires a nonempty rdm.dump_path for RDM output.");

        if (!rdm.contains("states")) return {0};
        const auto &states = rdm.at("states");
        std::vector<int> roots;
        if (states == "all")
        {
            for (int i = 0; i < targets; ++i) roots.push_back(i);
            return roots;
        }
        if (!states.is_array() || states.empty())
            throw std::invalid_argument("rdm.states must be a nonempty array of target indices or 'all'.");
        for (const auto &state : states)
        {
            if (!state.is_number_integer() || state < 0 || state >= targets)
                throw std::invalid_argument("rdm.states indices must be integers in [0, num_states).");
            const int i = state.get<int>();
            if (std::find(roots.begin(), roots.end(), i) != roots.end())
                throw std::invalid_argument("Duplicate index in rdm.states.");
            roots.push_back(i);
        }
        return roots;
    }

    // Old inputs may explicitly specify the previous default. Never silently
    // reinterpret a request to reconstruct a compressed checkpoint.
    inline void normalize_checkpoint_options(Option &solver)
    {
        auto it = solver.find("recalculate_z_on_load");
        if (it == solver.end()) return;
        if (*it != false)
            throw std::invalid_argument(
                "recalculate_z_on_load has been removed; omit it to restore the stored x and z.");
        solver.erase(it);
    }

    inline bool energy_correction_enabled(const Option &opt)
    {
        const auto &solver = opt.at("solver");
        const auto type = solver.value("type", "cdfci");
        if (type != "cdfci" && type != "mpi_cdfci") return false;
        if (!solver.contains(type)) return false;
        const auto &cdfci = solver.at(type);
        return cdfci.contains("energy_correction") &&
               cdfci.at("energy_correction").value("external", false);
    }

    inline int init_iteration(const Option &opt)
    {
        return opt.at("optimal_orbitals").at("init_iteration").get<int>();
    }

    inline int max_iteration(const Option &opt)
    {
        return opt.at("optimal_orbitals").at("max_iteration").get<int>();
    }

    inline int num_orbitals_compressed(const Option &opt)
    {
        return opt.at("optimal_orbitals").at("num_orbitals").get<int>();
    }

    inline std::string fcidump_path(const Option &opt)
    {
        return opt.at("hamiltonian").at("molecule").at("fcidump_path").get<std::string>();
    }

} // namespace option

Option default_tools_frozen_orbital_option()
{
    Option option = {
        // Required Options
        // "fcidump_path"
        // "fcidump_frozen_path"

        // Optional Options
        {"num_frozen_orbital", 0},
        {"frozen_orbital_list", Option::array()}};
    return option;
}

void validate_tools_frozen_orbital_option(Option &option, std::string const &prefix = ""s)
{
    if (option.is_null())
        throw std::invalid_argument(prefix + " is empty. "
                                             "Please define this option.");

    int num_frozen_orbital = option["num_frozen_orbital"];
    if (num_frozen_orbital < 0)
    {
        throw std::invalid_argument(prefix + "num_frozen_orbital is invalid. "
                                             "Please set a positive number.");
    }
    std::vector<Orbital> frozen_orbital_list = option["frozen_orbital_list"];
    // Allow only one frozen orbital configuration in the end
    // If 'frozen_orbital_list' is non-empty, it is used and
    // 'num_frozen_orbital' option is ignored. If 'frozen_orbital_list' is
    // empty (either from default setting or user setting) and
    // 'num_frozen_orbital' is nonzero, 'num_frozen_orbital' is adopted.
    if (frozen_orbital_list.size() > 0)
    {
        if (option["num_frozen_orbital"] > 0)
            std::cout << "Warning: 'frozen_orbital_list' is used and 'num_frozen_orbital' is ignored."
                      << std::endl
                      << std::endl;
        option.erase("num_frozen_orbital");
    }
    else
    {
        if (option["num_frozen_orbital"] > 0)
            option.erase("frozen_orbital_list");
        else
            option.erase("num_frozen_orbital");
    }
}

Option default_tools_symmetry_connection_option()
{
    Option option = {
        // Required Options
        // "fcidump_path"

        // Optional Options
        {"symmetry_group_list", Option::array()},
        {"one_body_connection", false},
        {"two_body_connection", false},
        {"threshold", 0.0}

        // Conditional Required Options
        // "gml_one_body_connection_path" if "one_body_connection" is true
        // "gml_two_body_connection_path" if "two_body_connection" is true
    };
    return option;
}

void validate_tools_symmetry_connection_option(Option &option, std::string const &prefix = ""s)
{
    if (option.is_null())
        throw std::invalid_argument(prefix + " is empty. "
                                             "Please define this option.");
}

#endif
