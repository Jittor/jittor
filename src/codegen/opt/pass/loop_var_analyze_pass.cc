// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"
#include "ops/reduce_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/reindex_op.h"
#include "ops/op_register.h"

namespace jittor {

#ifndef JT_DEFAULT_PARA_OPT_LEVEL
#define JT_DEFAULT_PARA_OPT_LEVEL 3
#endif
DEFINE_FLAG(int, para_opt_level, JT_DEFAULT_PARA_OPT_LEVEL, "para_opt_level");

void LoopVarAnalyzePass::run() {
    // loop_vars: opi_xx->shape[j]
    vector<string> loop_vars;
    // we use input var of reduce op as the loop var
    // TODO: consider reshape op
    auto& vars = op->vars;
    bool has_reduce = false, has_element = false;
    bool has_op = false;
    for (Op* op : this->op->ops) {
        auto& op_members = this->pm->oc->op_members;
        // TODO: fix it
        // ugly temp fix for index_var
        auto opid = this->op->get_node_id(op);
        if (op->is_op(op_ids::index()) &&
            op->inputs().size()+op->outputs().size() != op_members[opid].size()) {
            op_members[opid].insert(op_members[opid].begin(), "wtf");
        }
    }
    // LoopVarAnalyzePass has three steps:
    // 1. Find the appropriate variable and use its shape as loop variables.
    //      Those loop vars are store in "vector<string> loop_vars",
    //      e.g. op0_x->shape[0], op0_x->shape[1], op0_x->shape[2], ...
    // 2. Replace the loop variable of the fused op with those loop variable.
    //
    //      For example, previous code is :
    // 
    //      index_t op0_xshape0 = op0_x->shape[0];
    //      index_t op0_xshape1 = op0_x->shape[1];
    //      index_t op0_xshape2 = op0_x->shape[2];
    //      for (index_t op0_i0=0; op0_i0<op0_xshape0; op0_i0++)
    //          for (index_t op0_i1=0; op0_i1<op0_xshape1; op0_i1++)
    //              for (index_t op0_i2=0; op0_i2<op0_xshape2; op0_i2++)
    //                  ......
    //      index_t op1_yshape0 = op1_y->shape[0];
    //      index_t op1_yshape1 = op1_y->shape[1];
    //      index_t op1_yshape2 = op1_y->shape[2];
    //      for (index_t op1_y0=0; op1_y0<op1_yshape0; op1_y0++)
    //          for (index_t op1_y1=0; op1_y1<op1_yshape1; op1_y1++)
    //              for (index_t op1_y2=0; op1_y2<op1_yshape2; op1_y2++)
    //                  ......
    //
    //      After replace:
    //      
    //      index_t range0 = op0_x->shape[0];
    //      index_t range1 = op0_x->shape[1];
    //      index_t range2 = op0_x->shape[2];
    //      for (index_t op0_i0=0; op0_i0<range0; op0_i0++)
    //          for (index_t op0_i1=0; op0_i1<range1; op0_i1++)
    //              for (index_t op0_i2=0; op0_i2<range2; op0_i2++)
    //                  ......
    //      for (index_t op1_y0=0; op1_y0<range0; op1_y0++)
    //          for (index_t op1_y1=0; op1_y1<range1; op1_y1++)
    //              for (index_t op1_y2=0; op1_y2<range2; op1_y2++)
    //                  ......
    //
    // 3. Change the different aliases of the same variable to the same name
    //      For example, consider a computing graph: 
    //      op1 --> op2, op2's input is an alias of op1's output,
    //      Suppose the input of op2 is op2_x, the output of op1 is op1_y
    //      we replace op2_x with op1_y

    // TODO: find loop range in better way
    // we pick loop var from below priority:
    // 1. reduce input
    // 2. element input
    // 3. broadcast output
    
    // ugly fix multi different dim element input
    // (caused by force fused array op)
    int max_elm_dim = 0;
    int64 max_elm_size = 0;
    for (uint i=0; i<vars.size(); i++) {
        // output
        if (vars[i].type == 2) {
            Var* var = vars[i].var;
            Op* op = var->input();
            // A force-fused scalar array has no input and cannot supply a
            // loop range. Do not let it outrank the broadcast output.
            if (!pm->oc->op_exist(op) || op->is_op(op_ids::array()))
                continue;
            has_op = true;
            if (op->type() == OpType::reduce)
                has_reduce = true;
            if (op->type() == OpType::element) {
                has_element = true;
                max_elm_dim = std::max(max_elm_dim, op->outputs().front()->shape.size());
                if (max_elm_dim == op->outputs().front()->shape.size())
                    max_elm_size = std::max(max_elm_size, std::abs(op->outputs().front()->num));
            }
        }
    }
    for (uint i=0; i<vars.size(); i++) {
        // output
        if (vars[i].type == 2) {
            Var* var = vars[i].var;
            Op* op = var->input();
            if (!pm->oc->op_exist(op) || op->is_op(op_ids::array()))
                continue;
            if (has_reduce && op->type() != OpType::reduce)
                continue;
            if (has_element && !has_reduce && op->type() != OpType::element)
                continue;
            if (op->type() == OpType::element 
                && (op->outputs().front()->shape.size() != max_elm_dim || 
                    std::abs(op->outputs().front()->num) != max_elm_size))
                continue;
            Var* loop_var;
            if (op->type() == OpType::broadcast || op->is_op(op_ids::index())) {
                loop_var = op->output(0);
            } else {
                loop_var = op->inputs().front();
            }
            loop_vars.reserve(loop_var->shape.size());
            string vname = pm->oc->get_name_by_op_var(op, loop_var);
            ASSERT(vname!="__fill__");
            if (!loop_var->shape.size())
                loop_vars.emplace_back(vname+"->num");
            else
                for (uint j=0; j<loop_var->shape.size(); j++)
                    loop_vars.emplace_back(vname+"->shape["+S(j)+"]");
            break;
        }
    }
    ASSERT(!has_op || loop_vars.size()) << "Loop var not found." << op->ops;
    // if (loop_vars.size()==0) {
    //     LOGw << "TODO: loop var not found.";
    //     // return;
    // }
    vector<unique_ptr<KernelIR>> loop_var_defines;
    vector<string> loop_var_names;
    vector<string> unused;
    for (uint k=0; k<loop_vars.size(); k++) {
        std::stringstream loop_var_define;
        auto opi = split(loop_vars[k], "_").at(0);
        // op{op_i}_index_t range{k} = {var_i_name}->shape[{j}]
        loop_var_define << opi << "_index_t range" << k << 
            " = " << loop_vars[k] << ";";
        loop_var_defines.emplace_back(
            std::make_unique<KernelIR>(loop_var_define.str()));
        loop_var_names.emplace_back(string("range")+S(k));
        unused.emplace_back(loop_var_names.back());
    }
    number_of_ranges = loop_var_names.size();
    int member_count=pm->oc->total_member_count();

    ir->insert(member_count, loop_var_defines);
    // replace loop var
    vector<pair<string,string>> replace_vars;
    for (uint i=0; i<op->ops.size(); i++) {
        Op* opi = op->ops[i];
        uint ndim=0;
        uint64_t mask=0;
        vector<string> vnames;
        // loop var may not exist(relayed)
        if (!pm->oc->op_exist(opi))
            continue;
        if (opi->is_op(op_ids::array()))
            continue;
        if (opi->type() == OpType::reduce) {
            ndim = ((ReduceOp*)opi)->inputs().front()->shape.size();
            for (uint i=0; i<opi->inputs().size(); i++)
                vnames.push_back(pm->oc->get_name_by_op_input(opi, i));
        } else 
        if (opi->type() == OpType::broadcast) {
            ndim = ((BroadcastToOp*)opi)->outputs().front()->shape.size();
            for (uint o=0; o<opi->outputs().size(); o++)
                vnames.push_back(pm->oc->get_name_by_op_output(opi, o));
        } else {
            ndim = opi->outputs().front()->shape.size();
            for (uint o=0; o<opi->outputs().size(); o++)
                vnames.push_back(pm->oc->get_name_by_op_output(opi, o));
        }
        if (!ndim && loop_var_names.size())
            for (auto& vname : vnames)
                replace_vars.emplace_back(vname+"shape0", loop_var_names[0]);
        for (uint j=0; j<ndim; j++)
            if (!(mask>>j&1) && j<loop_var_names.size()) {
                for (auto& vname : vnames) {
                    // cannot replace extras shape
                    // TODO: optimize it
                    if (vname.find("extras") != string::npos)
                        continue;
                    // replace op{i}_{vname}shape{j} -> {loop_var_names[j]}
                    std::stringstream name1;
                    name1 << vname<<"shape"<<j;
                    auto& name2 = loop_var_names[j];
                    replace_vars.emplace_back(name1.str(), name2);
                }
            }
    }

    if (para_opt_level) {
        map<Var*, Op*> same_inputs;
        for (auto o : op->ops) {
            if (!pm->oc->op_exist(o))
                continue;
            int i_id = 0;
            for (auto& edge : o->_inputs) {
                i_id ++;
                if (edge.is_control())
                    continue;
                Var* i = edge.node->var();
                auto fi_id = op->get_node_id(i);
                if (op->vars.at(fi_id).type != 0)
                    continue;
                if (same_inputs.count(i)) {
                    auto j = same_inputs[i];
                    auto name1 = pm->oc->get_name_by_op_input(o, i_id-1);
                    auto name2 = pm->oc->get_name_by_op_var(j, i);
                    if (name1[0] == '_' || name2[0] == '_')
                        continue;
                    // replace name1 -> name2
                    replace_vars.emplace_back(name1+'p', name2+'p');
                } else {
                    auto name2 = pm->oc->get_name_by_op_var(o, i);
                    if (name2[0] == '_')
                        continue;
                    same_inputs[i] = o;
                }
            }
        }
    }
    
    for (auto& t : op->edges) {
        uint i,j,k,l;
        std::tie(i,j,k,l) = t;
        // virtual op holds all inputs
        if (i>=op->ops.size())
            continue;
        // loop var may not exist(relayed)
        auto opa = op->ops.at(i);
        auto opb = op->ops.at(k);
        if (!pm->oc->op_exist(opa) || !pm->oc->op_exist(opb))
            continue;
        // replace op{j}_{kname}* -> op{i}_{oname}*
        auto name1 = pm->oc->get_name_by_op_input(opb, l);
        auto name2 = pm->oc->get_name_by_op_output(opa, j);
        replace_vars.emplace_back(name1, name2);
    }

    // dirty fix wrong array fuse
    if (max_elm_size>1)
        for (int i=0; i<this->op->ops.size(); i++) {
            auto op = this->op->ops[i];
            if (op->type() == OpType::element &&
                !op->is_op(op_ids::array()) &&
                op->outputs().front()->num == 1) {
                replace_vars.emplace_back("op"+S(i)+"_xstride0", "0");
                replace_vars.emplace_back("op"+S(i)+"_ystride0", "0");
                replace_vars.emplace_back("op"+S(i)+"_zstride0", "0");
            }
        }
    
    
    LOGvvv << "replace_vars" << replace_vars;
    ir->replace(replace_vars);

    for (int i=0; i<this->op->ops.size(); i++) {
        auto op = this->op->ops[i];
        if (op->type() == OpType::element &&
            op->is_op(op_ids::array()) &&
            op->outputs().front()->num == 1) {
            ir->replace({{"op"+S(i)+"_outputshape0", "1"}});
        }
    }

    // fix index op stride not found
    replace_vars.clear();
    for (int i=0; i<this->op->ops.size(); i++) {
        auto op = this->op->ops[i];
        if (op->type() == OpType::element &&
            op->is_op(op_ids::index())) {
            for (int j=1; j<op->outputs().size(); j++)
                replace_vars.push_back({"op"+S(i)+"_x"+S(j)+"stride", "op"+S(i)+"_x0stride"});
        }
    }
    if (replace_vars.size())
        ir->replace(replace_vars);
    LOGvvvv << "KernelIR after replace\n" >> ir->to_string(0, true);
    // move define
    ir->move_loop_back();
    LOGvvvv << "KernelIR after move_loop_back\n" >> ir->to_string(0, true);

    // check reindex run arguments op
    for (Op* op : this->op->ops) {
        if (op->is_op(op_ids::reindex()) || op->is_op(op_ids::reindex_reduce())) {
            ReindexOp* rop = (ReindexOp*)op;
            vector<string> ss = rop->indexes;
            for (auto& s : rop->overflow_conditions) ss.push_back(s);
            for (auto& s : ss) {
                if (s.find("//") != string::npos) {
                    LOGf << "Arguments of reindex op should not contain '//' operation, please replace 'a//b' to 'int(a/b)', Arguments of reindex op: " << s << ss;
                }
            }
        }
    }
}

} // jittor
