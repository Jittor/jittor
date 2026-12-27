#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/cuda_fast_divmod_pass.h"
#include "utils/str_utils.h"
#include <regex>

namespace jittor {

// Collect only shape arguments and their row-major suffix products. Do
// not lift arbitrary kernel locals, storage strides or user expressions.
static map<string, string> shape_products(KernelIR* host, KernelIR* func) {
    map<string, string> values;
    for (auto& arg : func->inner) {
        if (!endswith(arg->get_attr(kir::dtype), "_index_t")) continue;
        const auto& name = arg->get_attr(kir::lvalue);
        auto* def = host->find_define(name);
        if (def && def->has_attr(kir::rvalue) &&
                def->attrs[kir::rvalue].find("->shape[") != string::npos)
            values[name] = name;
    }
    for (auto& stmt : func->children) {
        if (stmt->type != KernelIRType::define || !stmt->has_attr(kir::rvalue)) continue;
        const auto& name = stmt->attrs[kir::lvalue];
        const auto& rhs = stmt->attrs[kir::rvalue];
        if (!endswith(stmt->attrs[kir::dtype], "_index_t")) continue;
        if (rhs == "1") values[name] = "1";
        auto factors = split(rhs, "*");
        if (factors.size() != 2) continue;
        auto a = values.find(strip(factors[0])), b = values.find(strip(factors[1]));
        if (a != values.end() && b != values.end() && b->second == b->first)
            values[name] = a->second == "1" ? b->second : a->second + "*" + b->second;
    }
    return values;
}

void CudaFastDivmodPass::run() {
    for (auto* member : op->ops)
        if (member->uses_int64_index()) return;
    bool used = false;
    for (auto& call : ir->children) {
        if (!call->has_attr(kir::loop_func) || !call->has_attr(kir::code)) continue;
        auto& code = call->attrs[kir::code];
        auto* func = ir->find_define(call->attrs[kir::loop_func]);
        if (!func || !endswith(code, ");")) continue;
        auto values = shape_products(ir, func);
        map<string, string> magic;
        // Only match complete parenthesized logical coordinate expressions.
        // A substring match in a*b/d, a cast or a user's reindex formula
        // could silently change precedence or the dividend's signedness.
        func->dfs([&](unique_ptr<KernelIR>& stmt) {
            for (auto attr : {kir::code, kir::rvalue}) {
                if (!stmt->has_attr(attr)) continue;
                auto& text = stmt->attrs[attr];
                if (text.find_first_of("/%") == string::npos) continue;
                static const std::regex coordinate(
                    R"(\(\s*(op[0-9]+_i|id[0-9_]+)\s*([/%])\s*(\w+)(?:\s*%\s*(\w+))?\s*\))");
                std::smatch match;
                if (!std::regex_search(text, match, coordinate)) continue;
                const string n = match[1], d = match[3], mod = match[4];
                auto* index = stmt->find_define(n);
                if (!index || !endswith(index->get_attr(kir::dtype), "_index_t")
                        || !values.count(d) || (!mod.empty() && !values.count(mod))) continue;
                auto lower = [&](const string& numerator, const string& divisor, bool rem) {
                    const auto& value = values.at(divisor);
                    if (value == "1") return rem ? string("0") : numerator;
                    auto entry = magic.emplace(value, "jt_magic_" + divisor);
                    const auto& arg = entry.first->second;
                    if (entry.second) {
                        func->push_back("unsigned " + arg + ";", &func->inner);
                        code.insert(code.size()-2, ",jt_cuda_reciprocal(" + value + ")");
                    }
                    return string(rem ? "jt_cuda_mod(" : "jt_cuda_div(") +
                        numerator + ", " + divisor + ", " + arg + ")";
                };
                string result = lower(n, d, match[2] == "%");
                if (!mod.empty()) result = lower(result, mod, true);
                text.replace(match.position(), match.length(), "(" + result + ")");
            }
        });
        used |= !magic.empty();
    }
    if (used) ir->push_front("#include \"codegen/opt/pass/cuda_fast_divmod.h\"", &ir->before);
}

} // jittor
