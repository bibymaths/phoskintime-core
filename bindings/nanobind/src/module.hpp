// The classes of the module.
#pragma once

#include "common.hpp"

namespace pkt {

struct Model {
    std::unique_ptr<PktModel, void (*)(PktModel *)> handle{nullptr, pkt_model_free};
    mutable nb::object constants;  // made at the first use of the property; callers get copies (under the GIL)
};

struct Problem {
    std::unique_ptr<PktProblem, void (*)(PktProblem *)> handle{nullptr, pkt_problem_free};
    // made at the first use of a property (under the GIL); the arrays are handed out as copies
    mutable PktProblemSizes sizes{};
    mutable bool has_sizes = false;
    mutable nb::object arrays[6];
};

const PktModel *model_handle(nb::handle model);

// the typed calls and properties (typed.cpp), with the signatures of the generic ones
void register_typed_model(nb::class_<Model> &cls, const std::string &simulate_spec, const char *rhs_spec);
void register_typed_problem(nb::class_<Problem> &cls, const std::string &only_x, const std::string &density_spec);

void register_model(nb::module_ &m);
void register_problem(nb::module_ &m);
void register_functions(nb::module_ &m);
void register_report(nb::module_ &m);

}  // namespace pkt
