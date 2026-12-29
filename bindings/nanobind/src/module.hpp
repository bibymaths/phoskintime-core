// The classes of the module.
#pragma once

#include "common.hpp"

namespace pkt {

struct Model {
    std::unique_ptr<PktModel, void (*)(PktModel *)> handle{nullptr, pkt_model_free};
};

struct Problem {
    std::unique_ptr<PktProblem, void (*)(PktProblem *)> handle{nullptr, pkt_problem_free};
};

const PktModel *model_handle(nb::handle model);

void register_model(nb::module_ &m);
void register_problem(nb::module_ &m);
void register_functions(nb::module_ &m);
void register_report(nb::module_ &m);

}  // namespace pkt
