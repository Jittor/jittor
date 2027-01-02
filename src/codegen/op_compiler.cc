// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/code_source.h"
#include <cctype>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include "core/op.h"
#include "core/fused_op.h"
#include "codegen/op_compiler.h"
#include "codegen/source_line.h"
#include "codegen/nvrtc_compiler.h"
#include "codegen/jit_compiler.h"
#include "utils/cache_compile.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "ops/op_register.h"
#include "ops/composite/array_op.h"
#include "runtime/lock.h"
#include "runtime/device_state.h"
#include "codegen/opt/expr.h"
#include "bindings/pyjt/py_caller.h"
#include "runtime/profiler/step_trace.h"

namespace jittor {

static uint quoted_literal_end(const string& src, uint pos, uint end) {
    if (consume_quoted_literal(src, pos, end)) return pos;
    CHECK(0) << "Jit source error at line" << source_line_at(src, pos)
        << ": unterminated C++ quoted literal";
    return end;
}

static string line_directive_path(const string& path) {
    string escaped;
    escaped.reserve(path.size());
    for (char c : path) {
        if (c=='\\' || c=='\"') escaped += '\\';
        escaped += c;
    }
    return escaped;
}

static string annotate_jit_run_lines(const string& src, const string& path) {
    string annotated;
    string logical_path = path;
    size_t line = 1;
    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == string::npos) end = src.size();
        string source_line = src.substr(start, end-start);
        bool mapped_line = false;
        std::istringstream directive(source_line);
        string directive_name, mapped_path;
        size_t next_line = 0;
        if ((directive >> directive_name) && directive_name == "#line"
                && (directive >> next_line) && next_line) {
            directive >> std::ws;
            if (directive.eof()) {
                mapped_line = true;
            } else if (directive.peek() == '"' && (directive >> std::quoted(mapped_path))) {
                logical_path = mapped_path;
                mapped_line = true;
            }
            if (mapped_line) line = next_line;
        }
        if (!mapped_line && source_line.find("::jit_run() {") != string::npos)
            annotated += "#line " + S(line) + " \"" +
                line_directive_path(logical_path) + "\"\n";
        annotated += source_line;
        if (end < src.size()) annotated += '\n';
        start = end+1;
        if (!mapped_line) line++;
    }
    return annotated;
}

// A `#line` that restores the numbering in force at `pos`, for text spliced in
// there; empty when no directive precedes `pos` and the file's own numbering
// is the right one anyway.
static string line_directive_at(const string& src, size_t pos) {
    if (!pos) return "";
    size_t search = pos - 1;
    while (true) {
        size_t marker = src.rfind("#line ", search);
        if (marker == string::npos) return "";
        size_t line_start = marker;
        while (line_start > 0 && (src[line_start - 1] == ' ' || src[line_start - 1] == '\t'))
            --line_start;
        if (line_start == 0 || src[line_start - 1] == '\n') {
            size_t directive_end = src.find('\n', marker);
            if (directive_end != string::npos && directive_end < pos) {
                std::istringstream directive(src.substr(marker + 6, directive_end - marker - 6));
                size_t line = 0;
                string path;
                if ((directive >> line) && (directive >> std::quoted(path))) {
                    line += std::count(src.begin() + directive_end + 1, src.begin() + pos, '\n');
                    return "#line " + S(line) + " \"" + line_directive_path(path) + "\"\n";
                }
            }
        }
        if (marker == 0) return "";
        search = marker - 1;
    }
}

DECLARE_FLAG(string, jittor_path);

using namespace jit_compiler;

static bool isvar(char x) { return isalnum(x) || x == '_' || x == ':'; }

bool OpCompiler::try_get_op_var_by_name(const string& name, uint& op_id, uint& opvar_id, Op*& op, Var*& var) {
    // name: op{id}_{varname}
    if (!(name.size()>3 && name[0]=='o' && name[1]=='p')) return false;
    uint j=2;
    while (j<name.size() && isdigit(name[j])) j++;
    if (j<=2) return false;
    op_id = std::stoi(name.substr(2, j-2));
    if (op_members.size() <= op_id) return false;
    bool found = false;
    for (opvar_id=0 ;opvar_id < op_members[op_id].size(); opvar_id++) {
        if (op_members[op_id][opvar_id] == name) {
            found = true;
            break;
        }
    }
    if (!this->op || op_id >= this->op->ops.size()) return false;
    op = this->op->ops[op_id];
    if (!(found && opvar_id < op->inputs().size() + op->outputs().size()))
        return false;
    if (opvar_id >= op->inputs().size()) {
        auto iter = op->outputs().begin();
        for (uint t=op->inputs().size(); t<opvar_id; t++)
            iter++;
        var = *iter;
    } else {
        auto iter = op->inputs().begin();
        for (uint t=0; t<opvar_id; t++)
            iter++;
        var = *iter;
    }
    return true;
}

void OpCompiler::get_op_var_by_name(const string& name, uint& op_id, uint& opvar_id, Op*& op, Var*& var) {
    ASSERT(try_get_op_var_by_name(name, op_id, opvar_id, op, var))
        << "not a var member of this fused op:" << name;
}

string OpCompiler::get_name_by_op_var(Op* op, Var* var) {
    uint var_id=0;
    bool found = 0;
    for (Var* i : op->inputs()) {
        if (i==var) { 
            found = 1;
            break;
        }
        var_id++;
    }
    if (!found)
        for (Var* o : op->outputs()) {
            if (o==var) { 
                found = 1;
                break;
            }
            var_id++;
        }
    ASSERT(found);
    ASSERT(this->op);
    ASSERT(this->op->context);
    auto opid = this->op->context->node_id.at(op);
    ASSERT(opid<(int)op_members.size());
    auto& v = op_members[opid];
    ASSERT(var_id < v.size());
    return v[var_id];
}

string OpCompiler::get_name_by_op_input(Op* op, uint i) {
    return op_members.at(this->op->get_node_id(op)).at(i);
}

string OpCompiler::get_name_by_op_output(Op* op, uint i) {
    return op_members.at(this->op->get_node_id(op)).at(i+op->inputs().size());
}

bool OpCompiler::op_exist(Op* op) {
    return op_members.at(this->op->get_node_id(op)).size();
}

int OpCompiler::total_member_count() {
    int member_count=0;
    int i = 0;
    for (auto& v : op_members) {
        // array need a extra local var
        if (op->ops[i]->is_op(op_ids::array()))
            member_count += 1;
        if (op->ops[i]->is_op(op_ids::safe_clip()))
            member_count += 2;
        member_count += v.size();
        i += 1;
    }
    return member_count;
}

int64 OpCompiler::eval(const string& expr, const unordered_map<string,string>& vars) {
    if (expr.find("@") != string::npos) {
        string new_expr;
        for (size_t i=0; i<expr.size(); i++) {
            if (expr[i] != '@') new_expr += expr[i];
            else {
                size_t j=i+1;
                ASSERT(j < expr.size());
                // syntax @{...}
                //        ij    k
                if (expr[j] == '{') {
                    size_t k=j+1;
                    int presum = 1;
                    while (k<expr.size() && presum) {
                        if (expr[k] == '}')
                            presum--;
                        else if (expr[k] == '{')
                            presum++;
                        k++;
                    }
                    USER_CHECK(presum == 0) << "Unbalanced braces in JIT source";
                    new_expr += S(eval(expr.substr(j+1, k-j-2), vars));
                    i = k-1;
                    continue;
                } else {
                    if (expr[j] == '@') {
                        // syntax @@
                        i = j;
                        continue;
                    }
                    // syntax: @x
                    CHECK(isvar(expr[j])) << expr[j] << "is not var";
                    size_t k=j+1;
                    while (k<expr.size() && isvar(expr[k])) k++;
                    if (k<expr.size() && expr[k]=='(') {
                        // syntax @xx(...)
                        //        ij k    l
                        size_t l=k+1;
                        int presum = 1;
                        while (l<expr.size() && presum) {
                            if (expr[l] == ')')
                                presum--;
                            else if (expr[l] == '(')
                                presum++;
                            l++;
                        }
                        new_expr += precompile(vars, expr.substr(i, l-i));
                        i = l-1;
                        continue;
                    }
                    string var = expr.substr(j, k-j);
                    auto iter = vars.find(var);
                    USER_CHECK(iter != vars.end())
                        << "JIT variable " << var << " is not defined";
                    new_expr += iter->second;
                    i = k-1;
                }
            }
        }
        return eval(new_expr, vars);
    }
    auto e = expr::make(expr);
    e->dfs([&](expr::Expr* s) {
        if (s->is_sym()) {
            auto iter = vars.find(s->str);
            USER_CHECK(iter != vars.end())
                << "JIT variable " << s->str << " is not defined";
            auto e = expr::make(iter->second);
            s->swap(e.get());
        }
    });
    e = e->eval();
    ASSERT(e->is(expr::_int));
    return e->as_int();
}

void load_macros(const string& src, unordered_map<string,string>& macros) {
    LOGvvvv << "load_macros" << src;
    for (size_t i=0; i<src.size(); i++) {
        if (src[i] == '#') {
            // #define xxx(...)  xxx
            // i      jk  r    l p  q
            auto j=i+1;
            while (j<src.size() && src[j] != ' ') j++;
            if (j-i!=7 || src.substr(i,j-i) != "#define") {
                i = j;
                continue;
            }
            USER_CHECK(j < src.size()) << "Incomplete # directive in JIT source";
            auto k=j+1;
            while (k<src.size() && src[k] == ' ') k++;
            USER_CHECK(k < src.size()) << "Incomplete # directive in JIT source";
            auto l=k+1;
            while (l<src.size() && (src[l] != '\n' && src[l-1] != ')')) l++;
            auto p=l;
            while (p<src.size() && (src[p] == ' ')) p++;
            auto q=p;
            while (q<src.size() && (src[q] != '\n')) q++;
            // TODO: multiline macro
            auto r=k;
            while (r<l && src[r] != '(') r++;
            auto body = q>p ? src.substr(p,q-p) : "";
            auto args = "<"+ (r+1<l?src.substr(r+1,l-r-2):"") + ">";
            // header <args>body
            body = args + body;
            auto header = src.substr(k,r-k);
            LOGvvvv << "header:" << header << "body:" << body;
            macros[header] = body;
            i = q;
        }
    }
}

// Which op-type table this expansion should use.
//
// The translation unit's own `#define JIT_cuda`/`JIT_cpu` decides it -- *not*
// the process-wide `use_cuda` flag, which stays 1 for the host kernels a
// CUDA-enabled process compiles for CPU-resident Vars. Choosing by the runtime
// flag hands a host unit CUDA-only entries (::__habs, jittor::_signed_pow) and
// it fails to compile. A caller of precompile() that declares no backend has
// only the runtime flag to go on, which is what it used before.
static bool expand_op_target_is_cuda(const unordered_map<string,string>& defs) {
    if (defs.count("JIT_cuda")) return true;
    if (defs.count("JIT_cpu")) return false;
    return runtime_flag_use_cuda();
}

string expand_op_search(const vector<string>& args, bool is_cuda) {
    for (auto op_type : get_op_types()) {
        string ret = op_type->expand_op(args, is_cuda);
        if (ret.size())
            return ret;
    }
    // No registered OpByType provides a kernel for this op on these dtypes.
    // Emit a clear, user-facing message — this most commonly means the op is not
    // yet implemented for a particular dtype (e.g. complex64 / float16 / bfloat16)
    // — rather than the internal "No expand op pattern" wording, which reads like
    // an unrelated compiler bug once it is wrapped by the JIT compile error.
    string op = args.size() ? args[0] : string("?");
    unordered_set<string> seen;
    string dts;
    for (size_t i=1; i<args.size(); i+=2) {  // args = [op, T0,e0, T1,e1, ...]: dtypes at odd indices
        if (!seen.insert(args[i]).second) continue;
        if (dts.size()) dts += ", ";
        dts += args[i];
    }
    LOGf << "Op '" + op + "' is not supported for dtype(s): {" + dts + "}."
            " No compute kernel is registered for this operation on this dtype"
            " (it is most likely not implemented yet for this dtype)."
            " Internal codegen args:" << args;
    return "";
}

void expand_macro(const string& macro, const vector<string>& args, string& new_src) {
    LOGvvvv << "expand_macro" << macro << "args:" << args;
    if (macro.size() == 0 || macro[0] != '<') {
        new_src += macro;
        return;
    }
    auto i = macro.find(">");
    ASSERT(i != string::npos);
    // <a1, a2, ...>body
    //  j k        i
    unordered_map<string, int> args_map;
    for (uint j=1, l=0; j<i; l++) {
        uint k=j;
        while (k<i && macro[k] != ',') k++;
        args_map[macro.substr(j,k-j)] = l;
        j = k+1;
        while (j<i && macro[j] == ' ') j++;
    }
    ASSERTop(args.size(),==,args_map.size()) << "Number of macro args not match.";
    for (i=i+1; i<macro.size(); i++) {
        if (isvar(macro[i])) {
            uint j = i+1;
            while (j<macro.size() && isvar(macro[j])) j++;
            string var = macro.substr(i, j-i);
            auto iter = args_map.find(var);
            if (iter == args_map.end()) {
                new_src += var;
            } else {
                new_src += args[iter->second];
            }
            i = j-1;
            continue;
        }
        new_src += macro[i];
    }
}

string precompile(unordered_map<string,string> defs, string src, unordered_map<string, string>& macros) {
    string new_src;
    new_src.reserve(src.size());
    // dirty fix windows \r\n change line
    for (auto& c : src)
        if (c == '\r') c = '\n';
    for (size_t i=0; i<src.size(); i++) {
        try{
        if (src[i] == '/' && (i+1<src.size() && src[i+1] == '/')) {
            size_t j=i+1;
            while (j<src.size() && src[j] != '\n') j++;
            if (j<src.size()) j++;
            // remove comment
            // for (size_t k=i; k<j; k++) new_src += src[k];
            if (src[j-1]=='\n')
                new_src += '\n';
            i = j-1;
            continue;
        } else
        if (src[i] == '/' && (i+1<src.size() && src[i+1] == '*')) {
            size_t j=i+1;
            while (j<src.size() && !(src[j] == '/' && src[j-1] == '*')) j++;
            if (j<src.size()) j++;
            // remove comment
            // Preserve its newlines so diagnostics still name source lines.
            for (size_t k=i; k<j; k++)
                if (src[k] == '\n') new_src += '\n';
            i = j-1;
            continue;
        } else
        if (src[i] == '#') {
            // #include "a.h"
            // i       jk    l
            // #define xxx
            // i      jk  l
            auto j=i+1;
            while (j<src.size() && (src[j] != ' ' && src[j] != '\n')) j++;
            auto mstr = src.substr(i,j-i);
            if (mstr == "#if" || mstr == "#else" || mstr == "#endif") {
                new_src += mstr;
                i = j-1;
                continue;
            }
            USER_CHECK(j < src.size()) << "Incomplete # directive in JIT source";
            auto k=j+1;
            while (k<src.size() && src[k] == ' ' && src[k] != '\n') k++;
            USER_CHECK(k < src.size()) << "Incomplete # directive in JIT source";
            auto l=k+1;
            while (l<src.size() && (src[l] != '\n')) l++;
            if (src[k] == '"' && src[l-1] == '"' && j-i==8 && src.substr(i,j-i) == "#include") {
                auto inc = src.substr(k+1, l-k-2);
                if (inc.size()>=6 && inc.substr(inc.size()-6) == "defs.h") {
                    LOGvvvv << "Found defs include" << inc;
                    auto src_path = join(jittor_path, "src");
                    src_path = join(src_path, inc);
                    auto inc_src = read_all(_to_winstr(src_path));
                    // load_macros from include src
                    precompile(defs, inc_src, macros);
                    // we do not include defs.h
                    i = l;
                    continue;
                }
            } else
            if (j-i==7 && src.substr(i,j-i) == "#define") {
                load_macros(src.substr(i,l-i), macros);
            } else
            // #ifdef JITxxx
            // #else
            // #endif
            if (((j-i==6 && src.substr(i,j-i) == "#ifdef") ||
                (j-i==7 && src.substr(i,j-i) == "#ifndef")) && startswith(src, "JIT", k)) {
                bool is_ifndef = j-i==7;
                string key = src.substr(k, l-k);
                // find pair #endif and #else
                int presum = 1;
                size_t prev = l+1, ii = prev;
                string block, else_block;
                while (ii < src.size()) {
                    if (startswith(src, "#if", ii)) {
                        presum++;
                        ii += 3;
                        continue;
                    }
                    if (startswith(src, "#else", ii)) {
                        auto next_ii = ii+5;
                        // remove ' ' or '\n' after #else
                        if (next_ii<src.size() && (src[next_ii]==' ' || src[next_ii]=='\n'))
                            next_ii++;
                        if (presum==1) {
                            block = src.substr(prev, ii-prev);
                            prev = next_ii;
                        }
                        ii = next_ii;
                        continue;
                    }
                    if (startswith(src, "#endif", ii)) {
                        presum--;
                        auto next_ii = ii+6;
                        // remove ' ' or '\n' after #endif
                        if (next_ii<src.size() && (src[next_ii]==' ' || src[next_ii]=='\n'))
                            next_ii++;
                        if (presum==0) {
                            if (prev == l+1)
                                block = src.substr(prev, ii-prev);
                            else
                                else_block = src.substr(prev, ii-prev);
                            ii = next_ii;
                            break;
                        }
                        ii = next_ii;
                        continue;
                    }
                    ii++;
                }
                USER_CHECK(presum == 0) << "Unbalanced #if/#else in JIT source";
                if (is_ifndef) block.swap(else_block);
                if (defs.count(key) || macros.count(key)) {
                    new_src += precompile(defs, block, macros);
                } else {
                    new_src += precompile(defs, else_block, macros);
                }
                i = ii-1;
                continue;
            }
            for (auto k=i; k<l; k++) new_src += src[k];
            i= l-1;
            continue;
        } else
        if (src[i] == '@' && i+1<src.size()) {
            size_t j=i+1;
            // syntax @{...}
            //        ij    k
            if (src[j] == '{') {
                size_t k=j+1;
                int presum = 1;
                while (k<src.size() && presum) {
                    if (src[k] == '}')
                        presum--;
                    else if (src[k] == '{')
                        presum++;
                    k++;
                }
                USER_CHECK(presum == 0) << "Unbalanced braces in JIT source";
                new_src += S(OpCompiler::eval(src.substr(j+1, k-j-2), defs));
                i = k-1;
                continue;
            } else if (src[j] == '(') {
            // syntax @(...)
            //        ij    k
                size_t k=j+1;
                int presum = 1;
                while (k<src.size() && presum) {
                    if (src[k] == ')')
                        presum--;
                    else if (src[k] == '(')
                        presum++;
                    k++;
                }
                USER_CHECK(presum == 0) << "Unbalanced braces in JIT source";
                new_src += precompile(defs, src.substr(j+1, k-j-2), macros);
                i = k-1;
                continue;
            } else if (isvar(src[j])) {
                size_t k=j+1;
                while (k<src.size() && isvar(src[k])) k++;
                string expr = src.substr(j, k-j);
                // syntax for @python.module.function(args)
                if (expr == "python") {
                    while (k<src.size() && (isvar(src[k]) || src[k]=='.' )) k++;
                    string full_expr = src.substr(j, k-j);
                }
                int presum = 1;
                vector<int> comma;
                vector<string> args;
                size_t l = k+1;
                if (expr == "for" || expr == "if" || expr == "expand_macro" ||
                expr == "expand_op" ||
                    expr == "is_def" || expr == "python" ||
                    (k<src.size() && src[k]=='(')) {
                    // A directive without its argument list is the user's
                    // template being malformed, not an invariant of ours.
                    USER_CHECK(k < src.size() && src[k] == '(')
                        << "jit template directive @" + expr + " must be followed by '('";
                    comma.push_back(k);
                    while (l<src.size() && presum) {
                        if (src[l] == ')')
                            presum--;
                        else if (src[l] == '(')
                            presum++;
                        else if (presum == 1 && src[l] == ',')
                            comma.push_back(l);
                        l++;
                    }
                    USER_CHECK(presum == 0) << "Unbalanced braces in JIT source";
                    comma.push_back(l-1);
                    for (uint i=0; i+1<comma.size(); i++)
                        args.push_back(src.substr(comma[i]+1, comma[i+1]-comma[i]-1));
                }
                if (expr == "python") {
                    string full_expr = src.substr(j, k-j);
                    LOGvvv << "python call" << full_expr << args;
                    int presum = 0;
                    auto ll = l;
                    while (l<src.size()) {
                        if (src[l] == '{')
                            presum++;
                        else if (src[l] == '}')
                            presum--;
                        if (presum==0 && (src[l] == '}' || src[l] == ';'))
                            break;
                        l++;
                    }
                    USER_CHECK(l < src.size()) << "Unbalanced braces in JIT source";
                    auto full_src = src.substr(ll, l+1-ll);
                    i = l;
                    full_src = py_caller(
                        full_expr.substr(7),
                        args, {{"src",full_src}}
                    );
                    new_src += precompile(defs, full_src, macros);
                    continue;
                }
                // syntax @for(i, l, r, ...)
                //        ij  k             l
                if (expr == "for") {
                    USER_CHECK(args.size() >= 4u) << "@for takes at least 4 arguments";
                    string vi = args[0];
                    string vl = args[1];
                    string vr = args[2];
                    string vs = args[3];
                    auto vil = OpCompiler::eval(vl, defs);
                    auto vir = OpCompiler::eval(vr, defs);
                    int step = 1;
                    if (args.size() >= 5) {
                        step = OpCompiler::eval(vs, defs);
                        vs = args[4];
                        for (int i=5; i<args.size(); i++) {
                            vs += "," + args[i];
                        }
                    }
                    auto new_defs = defs;
                    LOGvvv << "Expand for" << expr >> "[" >> vil >> "," >> vir >> "," >> step >> "]";
                    USER_CHECK(step != 0) << "@for step must not be zero";
                    int total_step = 0;
                    // Stop on the bound being reached *in the step's direction*, not on
                    // equality: a 0-d input makes the stride templates spell
                    // @for(j, in0_dim-2, -1, -1, ...) as @for(j, -2, -1, -1, ...), whose
                    // counter walks away from -1 forever. Empty is the right expansion
                    // there -- a 0-d var has no strides to precompute -- and it is what
                    // range() would give.
                    for (auto vii=vil; step>0 ? vii<vir : vii>vir; vii+=step) {
                        total_step ++;
                        USER_CHECK(total_step < 1000)
                            << "JIT macro range expands to more than 1000 steps";
                        new_defs[vi] = S(vii);
                        new_src += precompile(new_defs, vs, macros);
                    }
                    i = l-1;
                    continue;
                } else
                if (expr == "if") {
                    // syntax: @if(cond, true[, false])
                    //         ij k                    l
                    USER_CHECK(args.size() >= 2u && args.size() <= 3u)
                        << "@if takes 2 or 3 arguments";
                    string vcond = args[0];
                    string vtrue = args[1];
                    string vfalse = args.size() == 3u ? args[2] : "";
                    int cond = OpCompiler::eval(vcond, defs);
                    new_src += precompile(defs, cond?vtrue:vfalse, macros);
                    i = l-1;
                    continue;
                } else
                if (expr == "is_def") {
                    USER_CHECK(args.size() == 1)
                        << "@is_def takes exactly one argument";
                    string vdef = args[0];
                    vdef = precompile(defs, vdef, macros);
                    if (defs.count(vdef) || macros.count(vdef))
                        new_src += "1";
                    else
                        new_src += "0";
                    i = l-1;
                    continue;
                } else
                if (expr == "expand_macro") {
                    // syntax: @expand_macro(macro, args)
                    //         ij           k            l
                    for (auto& arg : args) {
                        uint p=0;
                        while (p<arg.size() && arg[p] == ' ') p++;
                        arg = precompile(defs, arg.substr(p), macros);
                    }
                    string vmacro = args[0];
                    args.erase(args.begin());
                    auto iter = macros.find(vmacro);
                    string ns;
                    if (iter == macros.end()) {
                        if (defs.count(vmacro))
                            ns = defs[vmacro];
                        else
                            USER_ERROR << "JIT macro " << vmacro << " is not defined";
                    } else {
                        expand_macro(iter->second, args, ns);
                    }
                    new_src += precompile(defs, ns, macros);
                    i = l-1;
                    continue;
                } else
                if (expr == "expand_op") {
                    // syntax: @expand_op(args)
                    for (auto& arg : args) {
                        uint p=0;
                        while (p<arg.size() && arg[p] == ' ') p++;
                        arg = precompile(defs, arg.substr(p), macros);
                    }
                    string ns = expand_op_search(args, expand_op_target_is_cuda(defs));
                    new_src += precompile(defs, ns, macros);
                    i = l-1;
                    continue;
                } else
                if (expr == "define") {
                    // syntax: @define(macro, value)
                    //         ij     k             l
                    USER_CHECK(args.size() >= 1u)
                        << "@define needs at least a macro name";
                    new_src += "#define ";
                    auto key = precompile(defs, args[0], macros);
                    string value, src;
                    new_src += key;
                    if (args.size()>=2) {
                        new_src += " ";
                        string all_args = args[1];
                        for (int i=2; i<args.size(); i++) {
                            all_args += ',';
                            all_args += args[i];
                        }
                        src = precompile(defs, all_args, macros);
                        for (auto c : src) {
                            if (c == '\n')
                                value += " \\";
                            value += c;
                        }
                        new_src += value;
                    }
                    USER_CHECK(macros.count(key) == 0)
                        << "JIT macro " << key << " is already defined";
                    defs[key] = src;
                    macros[key] = value;
                    i = l-1;
                    continue;
                } else
                if (expr == "strcmp") {
                    // syntax: @strcmp(s1,s2)
                    //         ij     k      l
                    USER_CHECK(args.size() == 2u)
                        << "@strcmp takes exactly two arguments";
                    auto s1 = precompile(defs, args[0], macros);
                    auto s2 = precompile(defs, args[1], macros);
                    if (s1<s2) new_src += "-1"; else
                    if (s1==s2) new_src += "0"; else
                        new_src += "1";
                    i = l-1;
                    continue;
                } else
                if (expr == "alias") {
                    // syntax: @alias(s1,s2)
                    //         ij    k     l

                    // alias(a,b)
                    // a->b
                    // a_type->b_type
                    // a_dim -> b_dim
                    // for i in a_dim:
                    //   a_shapei -> b_shapei
                    //   a_stridei -> b_stridei
                    USER_CHECK(args.size() == 2u)
                        << "@alias takes exactly two arguments";
                    auto key = strip(precompile(defs, args[0], macros));
                    auto value = strip(precompile(defs, args[1], macros));
                    USER_CHECK(defs.count(value + "_dim"))
                        << "JIT variable " << value << " is not defined";
                    int dim = std::stoi(defs.at(value+"_dim"));
                    vector<string> keys = {"", "p", "dim", "type", "view"};
                    for (int i=0; i<dim; i++) {
                        keys.push_back("stride"+S(i));
                        keys.push_back("shape"+S(i));
                    }
                    new_src += '\n';
                    for (auto& s : keys) {
                        string from = value+"_"+s;
                        string to = key+"_"+s;
                        if (!s.size()) {
                            from = value;
                            to = key;
                        }
                        if (defs.count(from))
                            from = defs.at(from);
                        else if (macros.count(from))
                            from = macros.at(from);
                        defs[to] = from;
                        macros[to] = from;
                        new_src += "#define "+to+" "+from+"\n";
                    }
                    new_src += line_directive_at(src, l);
                    i = l-1;
                    continue;
                } else
                if (args.size()) {
                    // syntax: @e0(i0,i1,...,in) -> e0_p[i0*e0_stride0+i1*e0_stride1+...]
                    // and for 0-D tensors: @e0() -> e0_p[0]
                    USER_CHECK(expr.size()) << "@ call has an empty expression before '('";

                    int nid=(int)expr.size();
                    while (nid && isdigit(expr[nid-1])) nid--;
                    string prefix = expr.substr(0, nid);
                    string suffix = expr.substr(nid);
                    string dim;
                    if (expr == "x" && defs.count("XDIM")) {
                        dim = "XDIM";
                        prefix = "x";
                    } else
                    if (prefix == "e") {
                        // TODO: unify interface
                        prefix = "extras" + suffix;
                        dim = "EDIM" + suffix;
                    } else {
                        prefix = expr+"_";
                        dim = prefix + "dim";
                    }
                    USER_CHECK(macros.count(dim))
                        << expr << " is not a JIT variable or macro";
                    const bool empty_call = (args.size() == 1 && strip(args[0]).empty());
                    if (empty_call && macros.at(dim) == "0") {
                        new_src += prefix + "p[0]";
                        i = l-1;
                        continue;
                    }
                    const size_t nargs = empty_call ? 0 : args.size();
                    USER_CHECKop(macros.at(dim), ==, S(nargs))
                        << expr << " dimension does not match its argument count";
                    std::stringstream ss;
                    ss << prefix << "p[";
                    const bool debug_bounds = defs.count("__JT_CODE_DEBUG")
                        && defs.at("__JT_CODE_DEBUG") != "0";
                    for (uint ii=0; ii<args.size(); ii++) {
                        string arg = precompile(defs, args[ii], macros);
                        if (ii) ss << "+";
                        if (debug_bounds) {
                            ss << "jittor::jt_code_checked_axis(" << ii << ",(" << arg << "),"
                               << prefix << "shape" << ii << ")*" << prefix << "stride" << ii;
                        } else {
                            ss << '(' << arg << ")*" << prefix << "stride" << ii;
                        }
                    }
                    ss << ']';
                    new_src += ss.str();
                    i = l-1;
                    continue;
                }
                // syntax: @x
                auto iter = defs.find(expr);
                USER_CHECK(iter != defs.end())
                    << "JIT variable " << expr << " is not defined";
                new_src += precompile(defs, iter->second, macros);
                i = k-1;
                continue;
            } else if (src[j]=='@') {
                // seperater syntex: @@
                i++;
                continue;
            } else
                USER_ERROR << "Invalid @-syntax in JIT source; expected @var, @@, or a known @macro";
        } else
            new_src += src[i];
        } catch (std::exception& e) {
            int il = i, ir = i;
            while (il>0 && src[il-1] != '\n') il--;
            while (ir+1<src.size() && src[ir+1] != '\n') ir++;
            string this_line = src.substr(il, ir-il+1);
            throw_same_kind(e, string(e.what()) + "\nJit compiler error:\n" + this_line);
        }
    }
    return new_src;
}

string OpCompiler::precompile(const unordered_map<string,string>& defs, const string& src) {
    unordered_map<string, string> macros = defs;
    return jittor::precompile(defs, src, macros);
}

string OpCompiler::get_jit_src(Op* op, bool fused_member) {
    string name = op->name();
    string name2 = Op::op_name_to_file_name(name);
    string name3 = Op::file_name_to_class_name(name2);
    if (name == "fused") {
        string src = get_fused_src((FusedOp*)op);
        ASSERT(src.size());
        return src;
    }
    const auto& src_path = op->codegen().source_path;
    
    string begin_src = "", end_src = "";
    // source that need to be added after the last #include statement
    string after_include_src = "";
    auto jit_define = op->get_jit_define(fused_member);
    if (fused_member) {
        jit_define.emplace_back("JIT_fuser", "1");
#ifdef IS_ROCM
        if (op->execution_backend() == BackendId::Rocm)
            jit_define.emplace_back("JIT_rocm", "1");
#endif
    }
    // An interned code source: the key names it by token, the source is the
    // header and code it stands for (see ops/composite/code_source.h).
    for (size_t k = 0; k < jit_define.size(); k++) {
        if (jit_define[k].first != "HEADER" || !is_code_source_token(jit_define[k].second))
            continue;
        const string* tail = code_source_tail(jit_define[k].second);
        ASSERT(tail) << "code source token not interned in this process:" << jit_define[k].second;
        auto cut = tail->find("«CODE:");
        ASSERT(cut != string::npos) << "malformed interned code source";
        jit_define[k].second = tail->substr(0, cut);
        jit_define.emplace_back("CODE", tail->substr(cut + string("«CODE:").size()));
        break;
    }
    for (auto &t : jit_define) {
        // don't add CODE in define
        // this allowed comment exsit in CODE
        if (t.first == "CODE" || t.first == "HEADER"
                || t.first == "__JT_CODE_FLAGS_HASH"
                || t.first == "__JT_CODE_DEBUG")
            continue;
        string src = "#define " + t.first + " ";
        for (char c : t.second) {
            if (c=='\n') src += '\\';
            src += c;
        }
        src += '\n';
        if (startswith(t.first, "JIT"))
            begin_src += src;
        else
            after_include_src += src;
    }
    ASSERT(file_exist(_to_winstr(src_path))) << src_path;
    LOGvvv << "Read from" << src_path; 
    string src = read_all(_to_winstr(src_path));
    ASSERT(src.size()) << "Source read failed:" << src_path;
    src = annotate_jit_run_lines(src, src_path);

    unordered_map<string,string> defs(jit_define.begin(), jit_define.end());
    LOGvvv << "Precompile with key:" << defs;
    src = precompile(defs, src);

    // find the last occur of #include "..."\n
    auto pos = src.rfind("#include");
    if (pos == string::npos) pos=0;
    else {
        // find \n
        pos = src.find("\n", pos);
        if (pos == string::npos)
            pos = src.size();
        else
            pos++;
    }
    
    string new_src = begin_src + src.substr(0, pos) +
        after_include_src + line_directive_at(src, pos) + src.substr(pos) + "\n" + end_src;
    return new_src;
}

string OpCompiler::get_fused_src(FusedOp* op) {
    vector<string> op_srcs;
    vector<bool> relay_switch(op->context->vrm.relay_groups.size());
    for (uint i=0; i<relay_switch.size(); i++) {
        auto relay_key = "relay"+S(i);
        if (op->loop_options->count(relay_key) &&
            op->loop_options->at(relay_key) == 1)
            relay_switch[i] = 1;
    }
    auto relay_source = op->context->vrm.get_op_relay_info(op, relay_switch);
    std::set<pair<int,int>> relayed;
    for (uint oi=0; oi<op->ops.size(); oi++) {
        // relay group id, pair id
        auto p = relay_source[oi];
        if (p.first != -1) {
            if (relayed.count(p)) {
                op_srcs.push_back("");
                continue;
            }
            relayed.insert(p);
            auto src = op->context->vrm.get_relay_src(p.first, p.second);
            op_srcs.push_back(src);
            // op_srcs.push_back(get_relayed_src(src));
            continue;
        }
        Op* opi = op->ops[oi];
        string src = get_jit_src(opi, true);
        op_srcs.push_back(move(src));
    }
    return OpCompiler::__get_fused_src(op->ops, op_srcs, op_members);
}

static void fix_op_member(
    const vector<Op*>& ops,
    vector<vector<string>>& op_members
) {
    // fill op member: [in0, in1, ... inN, fill, fill, out0, out1, ...]
    for (int i=0; i<ops.size(); i++) {
        auto op = ops[i];
        auto var_num = op->inputs().size() + op->outputs().size();
        auto& member = op_members.at(i);
        if (!member.size()) {
            continue;
        }
        // A fused op whose member list is longer than its edges is not a
        // code-generation problem, it is a graph problem: the op was kept
        // while some of its outputs were freed, so its jit source names vars
        // that are no longer attached to it. Say which op and by how much,
        // instead of asserting a number.
        if (member.size() > var_num)
            LOGf << "op" << i << op->name() << "names" << member.size()
                << "vars in its jit source but has" << op->inputs().size()
                << "inputs and" << op->outputs().size() << "outputs."
                << "An op cannot be kept with only some of its outputs;"
                << "members:" << member;
        while (member.size() < var_num) {
            member.insert(member.end() - op->outputs().size(), "__fill__");
        }
    }
}

// ---------------------------------------------------------------------------
// Identifier renaming inside a fused kernel.
//
// __get_fused_src splices several ops' jit_run bodies into one function, so
// every op-local name gets an "op{i}_" prefix to keep the ops apart.  Names
// that are *not* op-local -- language keywords, types the runtime knows,
// members of the op struct -- have to be left alone, and are listed here.
//
// A name missing from these tables is not reported here: it is silently
// renamed, and the C++ compiler then complains about "op0_size_t", an
// identifier nobody wrote.  check_rename_conflict() below turns the common
// shape of that mistake back into a jittor-level error that names the
// identifier and the op.
// ---------------------------------------------------------------------------

// A member of an op struct that a jit_run body may name directly.
// is_var marks the Var* members: those additionally go into op_members, the
// positional input/output contract FusedOp relies on (see fix_op_member).
struct JitOpMember {
    const char* name;
    bool is_var;
};

static const JitOpMember jit_op_members[] = {
    {"x",       true},
    {"y",       true},
    {"z",       true},
    {"cond",    true},
    {"output",  true},
    {"extras",  true},
    // scalar members: bound like the others but not part of op_members
    {"left",    false},
    {"right",   false},
};

static const JitOpMember* find_jit_op_member(const string& s) {
    for (const auto& m : jit_op_members)
        if (s == m.name) return &m;
    return nullptr;
}

// Identifiers that can never be op-local, so they are never renamed:
// the C++ keyword set, the standard integer/size types, the CUDA builtins and
// the jittor runtime names an op body is allowed to reference.  Types
// registered through OpByType (int32/float32/float16/...) are checked
// separately at call time because they are registered dynamically.
static const unordered_set<string>& jit_reserved_identifiers() {
    static const unordered_set<string> reserved = {
        // --- C++ keywords, ISO/IEC 14882 [lex.key] -------------------------
        "alignas", "alignof", "and", "and_eq", "asm", "auto",
        "bitand", "bitor", "bool", "break",
        "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class",
        "co_await", "co_return", "co_yield", "compl", "concept", "const",
        "consteval", "constexpr", "constinit", "const_cast", "continue",
        "decltype", "default", "delete", "do", "double", "dynamic_cast",
        "else", "enum", "explicit", "export", "extern",
        "false", "float", "for", "friend", "goto",
        "if", "inline", "int", "long", "mutable",
        "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
        "operator", "or", "or_eq", "private", "protected", "public",
        "register", "reinterpret_cast", "requires", "return",
        "short", "signed", "sizeof", "static", "static_assert", "static_cast",
        "struct", "switch", "template", "this", "thread_local", "throw",
        "true", "try", "typedef", "typeid", "typename",
        "union", "unsigned", "using", "virtual", "void", "volatile",
        "wchar_t", "while", "xor", "xor_eq",
        // --- standard size / width types ----------------------------------
        "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
        "int8_t", "int16_t", "int32_t", "int64_t",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t",
        "uint", "ushort", "ulong", "std",
        // --- compiler / CUDA builtins -------------------------------------
        "__restrict__", "__restrict", "__inline__", "__forceinline__",
        "__global__", "__device__", "__host__", "__shared__", "__constant__",
        "_Pragma",
        "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize",
        "__syncthreads", "atomicAdd", "atomicCAS",
        // --- jittor runtime names -----------------------------------------
        "get_random_engine", "CHECK", "STRINGIZE",
        "Op", "Var", "Node", "itof", "assert", "ASSERT",
        "float64",
    };
    return reserved;
}

string OpCompiler::__get_fused_src(
    const vector<Op*>& ops,
    const vector<string>& op_srcs,
    vector<vector<string>>& op_members
) {
    string fused_begin;
    string fused_includes;
    string fused_defines;
    string fused_kernel_args;
    string fused_kernel;
    // definitions of fused_begin
    map<string,string> defs;
    unordered_set<string> kernel_args;
    op_members = vector<vector<string>>(op_srcs.size());
    fused_begin += "#define JIT 1\n";
    defs["JIT"] = "1";
    const string pattern = "::jit_run() {";
    // an identifier is left alone if it is reserved (jit_reserved_identifiers),
    // is a dtype registered by an OpByType, is qualified (contains "::"), or is
    // one of the LOG* macros; everything else is op-local and gets renamed.
    auto not_change = [&](const string& s) -> bool {
        if (jit_reserved_identifiers().count(s)) return true;
        for (auto op_type : get_op_types())
            if (op_type->types.count(s))
                return true;
        return (s.find("::") != string::npos) || (s.find("LOG") != string::npos);
    };
    // The XxxXxx of the last `XxxXxxOp::jit_run` in an op's source: the
    // whitespace-delimited token in front of it. This was
    // `std::regex_match(src, R"([^]*\s(\S*)Op::jit_run[^]*)")`, and
    // libstdc++'s matcher recurses once per character it consumes, so the
    // depth grew with the generated source: a rank-13 reduction (the generic
    // CPU matmul of two rank-12 tensors) is ~17,800 frames, which overflows a
    // compile thread's stack where threads get glibc's 2 MB default -- any
    // host whose `ulimit -s` is unlimited. A segfault, with no backtrace.
    auto jit_run_class_prefix = [](const string& src, string& name) {
        static const string marker = "Op::jit_run";
        auto end = src.rfind(marker);
        if (end == string::npos) return false;
        auto begin = end;
        while (begin > 0 && !std::isspace((unsigned char)src[begin-1])) begin--;
        if (begin == 0) return false;
        name = src.substr(begin, end - begin);
        return true;
    };
    for (uint oi=0; oi<op_srcs.size(); oi++) {
        const string& src = op_srcs[oi];
        if (src.size()==0) continue;
        if (src.find("@relay_op") != string::npos) {
            fused_kernel += src;
            continue;
        }
        if (ops[oi]->is_op(op_ids::array())) {
            string op_name = "op" + S(oi);
            string arg_name = op_name + "_output";
            string argp_name = op_name + "_outputp";
            string T = ((ArrayOp*)ops[oi])->output->dtype().to_cstring();

            fused_kernel_args += precompile({{"oi",S(oi)}, {"T", T}}, R"(
                Var* op@oi@@_output = ((ArrayOp*)(ops[@oi]))->output;
                @T op@oi@@_outputv = ((ArrayOp*)(ops[@oi]))->ptr<@T>()[0];
            )");


            fused_kernel += precompile({{"oi",S(oi)}, {"T", T}}, R"(
                @T* op@oi@@_outputp = op@oi@@_output->ptr<@T>();
                op@oi@@_outputp[0] = op@oi@@_outputv;
            )");



            fused_includes += "#include \"ops/composite/array_op.h\"\n";
            op_members[oi].push_back(arg_name);
            // auto opi = (ArrayOp*)(ops[i]);
            // auto opi_output = opi->output;
            // auto* opi_outputp = opi_output->ptr<T>();
            // opi_outputp[0] = ((T*)(opi->buffer.get()))[0];
            continue;
        }
        string name3;
        ASSERT(jit_run_class_prefix(src, name3)) << src;
        const string& source_path = ops[oi]->codegen().source_path;
        // macros this op defines, and the last identifier we renamed, both used
        // by check_rename_conflict below
        unordered_set<string> op_defines;
        string prev_renamed;
        uint prev_renamed_end = 0;
        // Two renamed identifiers with nothing but whitespace between them is a
        // declaration, so the first one was being used as a type name -- and we
        // just renamed that type out of existence.  Report it here, naming the
        // identifier, instead of letting the C++ compiler report an error about
        // an "op0_size_t" that appears nowhere in anybody's source.
        auto check_rename_conflict = [&](uint pos) {
            if (!prev_renamed.size() || pos <= prev_renamed_end) return;
            if (op_defines.count(prev_renamed)) return;
            for (uint p=prev_renamed_end; p<pos; p++)
                if (!(src[p]==' ' || src[p]=='\t' || src[p]=='\n' || src[p]=='\r'))
                    return;
            LOGf << source_path >> ':' >> source_line_at(src, pos)
                << ": Jit error: op" >> oi >> " (" >> ops[oi]->name() >> ") uses"
                << "identifier" >> '\'' >> prev_renamed >> '\''
                << "where C++ expects a type, but jittor does not know that name,"
                << "so it renamed it to" >> '\'' >> ("op"+S(oi)+"_"+prev_renamed) >> "'."
                << "\nIdentifiers inside a fused op are op-local unless they are"
                << "reserved. If this is a global name (a keyword, a standard type,"
                << "a runtime helper), add it to jit_reserved_identifiers() in"
                << "op_compiler.cc; if it is meant to be op-local, give it a"
                << "#define in this op so it is renamed together with its uses.";
        };
        for (uint i=0; i<src.size(); i++) {
            if (src[i] == '#' &&
                (i+1<src.size() && src[i+1] == 'i') &&
                (i+2<src.size() && src[i+2] == 'n'))
            {
                // #include ...
                uint j=i+1;
                while (j<src.size() && src[j] != '\n') j++;
                if (j<src.size()) j++;
                for (uint k=i; k<j; k++) fused_includes += src[k];
                i = j-1;
                continue;
            }
            if (src[i] == '#' && (i+1<src.size() && src[i+1] == 'd')) {
                // #define aaa bbb
                // i       j  k   l
                // TODO: multi-line define
                uint j=i+1;
                while (j<src.size() && src[j] != ' ') j++;
                while (j<src.size() && src[j] == ' ') j++;
                uint k=j;
                while (k<src.size() && src[k] != ' ') k++;
                uint l=k;
                while (l<src.size() && src[l] != '\n') l++;
                if (l<src.size()) l++;
                CHECK(i<j && j<k && k<l);
                // define startswith JIT should be added at the very beginning
                if (startswith(src, "JIT", j)) {
                    string key = src.substr(j,k-j);
                    string value = src.substr(k+1, l-k-2);
                    if (defs.count(key))
                        CHECKop(defs[key],==,value);
                    else {
                        defs[key] = value;
                        fused_begin += "#define ";
                        for (; j<l; j++) fused_begin += src[j];
                    }
                    j = l;
                } else {
                    // op-local macro: "#define T float32" -> "#define op0_T float32".
                    // Remember the name: a renamed macro standing where C++ wants
                    // a type is legitimate (that is what "index_t"/"Tx" are), so
                    // check_rename_conflict below must not flag it.
                    auto macro_name = src.substr(j, k-j);
                    auto paren = macro_name.find('(');
                    if (paren != string::npos)
                        macro_name = macro_name.substr(0, paren);
                    op_defines.insert(macro_name);
                    fused_defines += "#define op" + S(oi) + "_";
                    for (; j<l; j++) fused_defines += src[j];
                }
                i = j-1;
                continue;
            }
            // find the first function match the pattern "jit_run"
            bool found = true;
            for (uint j=0; j<pattern.size(); j++)
                if (pattern[j] != src[i+j]) {
                    found = false;
                    break;
                }
            if (!found) continue;
            uint j = i+pattern.size();
            uint k = j;
            int presum = 1;
            while (k<src.size() && presum) {
                if (src[k]=='\'' || src[k]=='\"') {
                    k = quoted_literal_end(src, k, src.size());
                    continue;
                }
                if (src[k] == '}')
                    presum--;
                else if (src[k] == '{')
                    presum++;
                k++;
            }
            USER_CHECK(presum == 0) << source_path << ':' << source_line_at(src, j)
                << ": unbalanced braces in JIT source";
            uint body_line = source_line_at(src, j);
            auto marker = src.rfind("#line ", i);
            if (marker != string::npos) {
                uint number = marker+6;
                uint number_end = number;
                while (number_end<src.size() && isdigit(src[number_end]))
                    number_end++;
                if (number_end > number)
                    body_line = std::stoi(src.substr(number, number_end-number));
            }
            fused_kernel += "\n#line " + S(body_line) + " \"" +
                line_directive_path(source_path) + "\"\n";
            for (;j < k-2; j++) {
                if (src[j]=='\'' || src[j]=='\"') {
                    uint end = quoted_literal_end(src, j, k-1);
                    fused_kernel += src.substr(j, end-j);
                    j = end-1;
                    continue;
                }
                if (isvar(src[j])) {
                    uint l=j;
                    while (l<src.size() && isvar(src[l])) l++;
                    auto var = src.substr(j, l-j);
                    const JitOpMember* op_member = nullptr;
                    if (var[0] == ':' || isdigit(var[0]) || not_change(var) || src[j-1]=='.' || src[j-1]=='>') {} else
                    if ((op_member = find_jit_op_member(var))) {
                        bool is_member = op_member->is_var;
                        check_rename_conflict(j);
                        string arg_name = "op" + S(oi) + "_" + var;
                        if (l<src.size() && src[l]=='[') {
                            // handle extras[...]
                            //              l   r
                            uint r = l+1;
                            while (r<src.size() && src[r]!=']') r++;
                            ASSERT(r<src.size());
                            for (uint i=l+1; i<r; i++) {
                                ASSERT(isdigit(src[i]));
                                arg_name += src[i];
                            }
                            l = r+1;
                            var = src.substr(j, l-j);
                            // arg_name = opi_extra0
                            // var = extra[0]
                        }
                        if (!kernel_args.count(arg_name)) {
                            fused_kernel_args +=
                                string("    auto ") + arg_name +
                                " = (("+name3+"Op*)(ops[" + S(oi) + "]))->" + var;
                            fused_kernel_args += ";\n";
                            kernel_args.insert(arg_name);
                            if (is_member)
                                op_members[oi].push_back(arg_name);
                        }
                        fused_kernel += arg_name;
                        prev_renamed = var;
                        prev_renamed_end = l;
                        j = l-1;
                        continue;
                    } else {
                        check_rename_conflict(j);
                        fused_kernel += "op" + S(oi) + "_";
                        prev_renamed = var;
                        prev_renamed_end = l;
                    }
                    for (uint p=j; p<l; p++) fused_kernel += src[p];
                    j = l-1;
                    continue;
                }
                fused_kernel += src[j];
            }
            break;
        }
    }
    fix_op_member(ops, op_members);
    CHECK(!(defs.count("JIT_cpu") && defs.count("JIT_cuda")))
        << "CPU op and GPU op cannot be fused together.";

    fused_kernel = fused_kernel_args + "\n" + fused_kernel;
    LOGvvvv << "Fused kernel:\n" >> fused_kernel;
    
    auto fused_src = fused_begin + fused_includes +
        "\n#include <assert.h>\n" + 
        "\n#include \"core/fused_op.h\"\n" +
        fused_defines + '\n' +
        "void jittor::FusedOp::jit_run() {\n" + fused_kernel + "\n}\n";
        
    // we assume the member name is in lexicographical order
    // for (auto& v : op_members) std::sort(v.begin(), v.end());

    return fused_src;
}

string OpCompiler::get_src() {
    if (op==nullptr) return src;
    for (const auto& p : *op->loop_options)
        if (startswith(p.first, "relay")) {
            // return get jit src if has relay op
            return get_jit_src(op);
        }
    return src;
}

OpCompiler::OpCompiler(Op* op) {
    _op = op;
    this->op = op->is_op(op_ids::fused()) ? (FusedOp*)op : nullptr;
    src = get_jit_src(op);
}

jit_op_entry_t OpCompiler::compile(const string& jit_key, const string& src) {
    // add extra flags for custom ops
    bool is_cuda = _op->executes_on_accelerator();
    string extra_flags = _op->codegen().extra_flags;
    auto add_compile_flags = [&](const loop_options_t& options) {
        for (auto& kv : options) {
            if (kv.second && startswith(kv.first, "FLAGS:"))
                extra_flags += " " + kv.first.substr(6) + " ";
        }
    };
    if (op) {
        // The fused wrapper has no custom library flags of its own. Keep
        // each constituent's include paths, defines and link flags: its
        // extracted body still depends on them, and cache_compile must hash
        // the same options used to compile it. Emit each bundle once while
        // preserving operator order.
        unordered_set<string> seen;
        for (auto* member : op->ops) {
            const auto& flags = member->codegen().extra_flags;
            if (!flags.empty() && seen.insert(flags).second)
                extra_flags += " " + flags;
        }
        add_compile_flags(*op->loop_options);
    } else {
        for (auto v : _op->outputs())
            if (v->loop_options)
                add_compile_flags(v->loop_options.data());
    }
    return jit_compiler::compile(jit_key, src, is_cuda, extra_flags);
}

jit_op_entry_t do_compile_inner(Op* op) {
    if (op->is_op(op_ids::code())) {
        string jit_key = op->get_jit_key(get_jk());
        if (auto nvrtc_entry = nvrtc_try_compile_code_op(op, jit_key)) {
            return nvrtc_entry;
        }
    }
    OpCompiler oc(op);
    string* src = &oc.src;
    for (auto op_type : get_op_types())
        op_type->post_pass(&oc);
    string src_after_passes;
    // if is fused op
    if (oc.op) {
        TunerManager tm(&oc);
        src_after_passes = tm.tune();
        src = &src_after_passes;
    }
    op->optimize_generated_source(*src);
    auto ret = oc.compile(op->get_jit_key(get_jk()), *src);
    return ret;
}

jit_op_entry_t compile_registered_source(Op* op) { return do_compile_inner(op); }

jit_op_entry_t OpCompiler::do_compile(Op* op) {
    // Code generation and compilation (or loading the cached kernel).
    StepTraceCompileScope trace_compile;
    auto compile = op->implementation().kernel.compile;
    // The build lock used to be taken here, around everything, so a cache hit
    // waited for it exactly as long as a compile would have. Code generation
    // and tuning touch no shared file at all, and the cache decision itself is
    // a read; jit_compiler::compile() now takes the lock only when it actually
    // has to build. See the fast path there for why an unlocked read is safe.
    if (!compile || compile == compile_registered_source)
        return do_compile_inner(op);
    // A backend-supplied compiler (ACL today) writes into the cache by its own
    // rules, with no published-key protocol to lean on, so it keeps the old
    // whole-call lock.
    jittor::lock_guard lg;
    return compile(op);
}

}
