#pragma once
#include "acl_jittor.h"
#include "acl_code_data.h"
#include <memory>
namespace jittor {
inline string acl_code_text(const acl_data::AclDataValue& value, bool layout) {
    string text;
    for (auto byte : value.int_values) {
        if (byte < 0 || byte > 255) acl_data::user_error("ACL text attribute byte out of range");
        text.push_back(static_cast<char>(byte));
    }
    if (layout ? (text != "BSH" && text != "SBH" && text != "BSND" && text != "BNSD" && text != "TND" && text != "PA_BSND")
        : (text != "ReLU" && text != "Rsqrt" && text != "Log2" && text != "Exp" && text != "Expm1"
           && text != "Reciprocal" && text != "Sign" && text != "Trunc"
           && text != "IsFinite" && text != "IsInf"))
        acl_data::user_error("unsupported ACL text attribute: " + text);
    return text;
}
template<class Runner> auto acl_set_cube(Runner& op, int64_t value, int)
    -> decltype(op.cube_math_type = 0, void()) {
    if (value < 0 || value > 3) acl_data::user_error("invalid cube math type");
    op.cube_math_type = static_cast<int>(value);
}
template<class Runner> void acl_set_cube(Runner&, int64_t, long) {
    acl_data::internal_error("runner has no cube math field");
}
template<class Runner> auto acl_set_swiglu_dim(Runner& op, int64_t value, int)
    -> decltype(op.dim = value, void()) { op.dim = value; }
template<class Runner> void acl_set_swiglu_dim(Runner&, int64_t, long) {
    acl_data::internal_error("runner has no SwiGlu dimension field");
}
template<class Runner> auto acl_set_roll(Runner& op, const vector<int64_t>& shifts, const vector<int64_t>& dims, int)
    -> decltype(op.shifts = shifts, op.dims = dims, void()) { op.shifts = shifts; op.dims = dims; }
template<class Runner> void acl_set_roll(Runner&, const vector<int64_t>&, const vector<int64_t>&, long) {
    acl_data::internal_error("runner has no roll fields");
}
template<class Runner> auto acl_set_truth_reduce(Runner& op, bool reduce_all, int)
    -> decltype(op.reduce_all = reduce_all, void()) {
    op.reduce_all = reduce_all;
    op.name = reduce_all ? "All" : "Any";
}
template<class Runner> void acl_set_truth_reduce(Runner&, bool, long) {
    acl_data::internal_error("runner has no TruthReduce fields");
}
template<class Runner> auto acl_set_pad_nd(Runner& op, const vector<int64_t>& pads, double value, int)
    -> decltype(op.pads = pads, op.value = value, void()) { op.pads = pads; op.value = value; }
template<class Runner> void acl_set_pad_nd(Runner&, const vector<int64_t>&, double, long) {
    acl_data::internal_error("runner has no ConstantPadNd fields");
}
template<class Runner> auto acl_set_sort(Runner& op, bool stable, int64_t dim, bool descending, int)
    -> decltype(op.stable = stable, op.dim = dim, op.descending = descending, void()) {
    op.stable = stable;
    op.dim = dim;
    op.descending = descending;
}
template<class Runner> void acl_set_sort(Runner&, bool, int64_t, bool, long) {
    acl_data::internal_error("runner has no Sort fields");
}
inline acl_data::AclAttrSchema acl_code_attribute_schema(const string& name) {
    using Type = acl_data::AclDataType;
    auto required = [](Type type) { acl_data::AclAttrField field; field.type=type; return field; };
    auto defaulted = [](acl_data::AclDataValue value) { acl_data::AclAttrField field; field.type=value.type;
        field.required=false; field.has_default=true; field.default_value=std::move(value); return field; };

    if (name == "Gelu" || name == "GeluBackward") return {{"approximate", required(Type::int64)}};
    if (name == "Softmax" || name == "LogSoftmax" || name == "LogSoftmaxBackward") return {{"dim", required(Type::int64)}};
    if (name == "IndexSelect" || name == "IndexSelectBackward") return {{"dim", required(Type::int64)}};
    if (name == "ConstantPadNd") return {{"pads", required(Type::int64_vector)}, {"value", required(Type::float64)}};
    if (name == "SwiGlu" || name == "SwiGluBackward") return {{"dim", required(Type::int64)}};
    if (name == "SoftmaxBackward") return {{"dim", required(Type::int64)}};
    if (name == "Triu" || name == "Tril" || name == "Diag") return {{"diagonal", required(Type::int64)}};
    if (name == "Cummin" || name == "Cummax") return {{"dim", required(Type::int64)}};
    if (name == "Histc") return {{"bins", required(Type::int64)}, {"minVal", required(Type::float64)}, {"maxVal", required(Type::float64)}};
    if (name == "Atan2" || name == "Median" || name == "LogAddExp") return {};
    if (name == "ClampScalar") return {{"minVal", required(Type::float64)}, {"maxVal", required(Type::float64)}, {"hasMin", required(Type::boolean)}, {"hasMax", required(Type::boolean)}};
    if (name == "Hardtanh" || name == "HardtanhBackward") return {{"minVal", required(Type::float64)}, {"maxVal", required(Type::float64)}};
    if (name == "Softplus" || name == "SoftplusBackward") return {{"beta", required(Type::float64)}, {"threshold", required(Type::float64)}};
    if (name == "Elu" || name == "EluBackward") return {{"alpha", required(Type::float64)}, {"scale", required(Type::float64)}, {"inputScale", required(Type::float64)}, {"isResult", required(Type::boolean)}};
    if (name == "Celu") return {{"alpha", required(Type::float64)}};
    if (name == "Glu" || name == "GluBackward") return {{"dim", required(Type::int64)}};
    if (name == "BinaryCrossEntropy" || name == "BinaryCrossEntropyBackward"
        || name == "BinaryCrossEntropyWithLogits" || name == "BinaryCrossEntropyWithLogitsBackward"
        || name == "SmoothL1Loss" || name == "SmoothL1LossBackward"
        || name == "NLLLoss" || name == "NLLLossBackward"
        || name == "CrossEntropyNLL" || name == "CrossEntropyNLLBackward")
        return {{"reduction", required(Type::int64)}, {"beta", required(Type::float64)}, {"ignoreIndex", required(Type::int64)}, {"hasWeight", required(Type::boolean)}, {"hasPosWeight", required(Type::boolean)}};
    if (name == "LogSumExp" || name == "Std" || name == "VarCorrection")
        return {{"dims", required(Type::int64_vector)}, {"correction", required(Type::int64)}, {"keepdim", required(Type::boolean)}};
    if (name == "Argsort") return {{"dim", required(Type::int64)}, {"descending", required(Type::boolean)}};
    if (name == "Kthvalue") return {{"k", required(Type::int64)}, {"dim", required(Type::int64)}, {"keepdim", required(Type::boolean)}};
    if (name == "MedianDim") return {{"dim", required(Type::int64)}, {"keepdim", required(Type::boolean)}};
    if (name == "SearchSorted") return {{"outInt32", required(Type::boolean)}, {"right", required(Type::boolean)}};
    if (name == "Unique2") return {{"sorted", required(Type::boolean)}, {"returnInverse", required(Type::boolean)}, {"returnCounts", required(Type::boolean)}};
    if (name == "GridSampler2D" || name == "GridSampler2DBackward") return {{"interpolationMode", required(Type::int64)}, {"paddingMode", required(Type::int64)}, {"alignCorners", required(Type::boolean)}};
    if (name == "SpatialPad" || name == "SpatialPadBackward") return {{"padding", required(Type::int64_vector)}, {"mode", required(Type::int64)}, {"dims", required(Type::int64)}};
    if (name == "ConvTranspose2dBackward") return {{"convStrides", required(Type::int64_vector)}, {"convPads", required(Type::int64_vector)}, {"convDilations", required(Type::int64_vector)}, {"group", required(Type::int64)}, {"convOutPads", required(Type::int64_vector)}, {"cube_math_type", required(Type::int64)}};
    if (name == "Avgpool3d" || name == "Avgpool3dBackward" || name == "Maxpool3d" || name == "Maxpool3dBackward") return {{"kernel_size", required(Type::int64_vector)}, {"poolStrides", required(Type::int64_vector)}, {"poolPads", required(Type::int64_vector)}, {"poolDilations", required(Type::int64_vector)}, {"poolCeil", required(Type::boolean)}, {"countIncludePad", required(Type::boolean)}};
    if (name == "UpsampleBilinear2dBackward") return {{"outputSize", required(Type::int64_vector)}, {"inputSize", required(Type::int64_vector)}, {"alignCorners", required(Type::boolean)}};
    if (name == "Flip") return {{"axes", required(Type::int64_vector)}};
    if (name == "Transpose") return {{"axes", required(Type::int64_vector)}};
    if (name == "Cumsum") return {{"dim", required(Type::int64)}};
    if (name == "Gather") return {{"dim", required(Type::int64)}};
    if (name == "GatherV2") return {{"dim", required(Type::int64)}};
    if (name == "IndexCopy") return {{"dim", required(Type::int64)}};
    if (name == "Scatter") return {{"axis", required(Type::int64)}, {"reduction", required(Type::int64)}};
    if (name == "Conv2d") return {{"convStrides", required(Type::int64_vector)}, {"convPads", required(Type::int64_vector)}, {"convDilations", required(Type::int64_vector)}, {"group", required(Type::int64)}, {"convOutPads", required(Type::int64_vector)}, {"cube_math_type", required(Type::int64)}, {"is_transposed", defaulted(acl_data::AclDataValue::bool_value_of(false))}};
    if (name == "Conv2dBackward") return {{"convStrides", required(Type::int64_vector)}, {"convPads", required(Type::int64_vector)}, {"convDilations", required(Type::int64_vector)}, {"group", required(Type::int64)}, {"convOutPads", required(Type::int64_vector)}, {"cube_math_type", required(Type::int64)}};
    if (name == "BatchNorm") return {{"is_train", required(Type::boolean)}, {"momentum", required(Type::float64)}, {"eps", required(Type::float64)}};
    if (name == "BatchNormBackward") return {{"is_train", required(Type::boolean)}, {"momentum", required(Type::float64)}, {"eps", required(Type::float64)}};
    if (name == "LayerNorm") return {{"eps", required(Type::float64)}, {"normalizedShape", required(Type::int64_vector)}};
    if (name == "LayerNormBackward") return {{"eps", required(Type::float64)}, {"normalizedShape", required(Type::int64_vector)}};
    if (name == "GroupNorm") return {{"batch", required(Type::int64)}, {"channels", required(Type::int64)}, {"spatialSize", required(Type::int64)}, {"groups", required(Type::int64)}, {"eps", required(Type::float64)}};
    if (name == "GroupNormBackward") return {{"batch", required(Type::int64)}, {"channels", required(Type::int64)}, {"spatialSize", required(Type::int64)}, {"groups", required(Type::int64)}, {"eps", required(Type::float64)}};
    if (name == "RmsNorm") return {{"eps", required(Type::float64)}};
    if (name == "AdaptiveAvgPool2d") return {{"outputSize", required(Type::int64_vector)}};
    if (name == "AdaptiveAvgPool2dBackward") return {};
    if (name == "Maxpool") return {{"kernel_size", required(Type::int64_vector)}, {"poolStrides", required(Type::int64_vector)}, {"poolPads", required(Type::int64_vector)}, {"poolDilations", required(Type::int64_vector)}, {"poolCeil", required(Type::boolean)}, {"countIncludePad", required(Type::boolean)}};
    if (name == "Avgpool") return {{"kernel_size", required(Type::int64_vector)}, {"poolStrides", required(Type::int64_vector)}, {"poolPads", required(Type::int64_vector)}, {"poolDilations", required(Type::int64_vector)}, {"poolCeil", required(Type::boolean)}, {"countIncludePad", required(Type::boolean)}};
    if (name == "MaxpoolBackward") return {{"kernel_size", required(Type::int64_vector)}, {"poolStrides", required(Type::int64_vector)}, {"poolPads", required(Type::int64_vector)}, {"poolDilations", required(Type::int64_vector)}, {"poolCeil", required(Type::boolean)}, {"countIncludePad", required(Type::boolean)}};
    if (name == "AvgpoolBackward") return {{"kernel_size", required(Type::int64_vector)}, {"poolStrides", required(Type::int64_vector)}, {"poolPads", required(Type::int64_vector)}, {"poolDilations", required(Type::int64_vector)}, {"poolCeil", required(Type::boolean)}, {"countIncludePad", required(Type::boolean)}};
    if (name == "UpsampleNearest2d") return {{"outputSize", required(Type::int64_vector)}, {"inputSize", required(Type::int64_vector)}};
    if (name == "UpsampleBicubic2d") return {{"outputSize", required(Type::int64_vector)}, {"inputSize", required(Type::int64_vector)}};
    if (name == "UpsampleBilinear2d") return {{"outputSize", required(Type::int64_vector)}, {"inputSize", required(Type::int64_vector)}, {"alignCorners", required(Type::boolean)}};
    if (name == "UpsampleNearest2dBackward") return {{"outputSize", required(Type::int64_vector)}, {"inputSize", required(Type::int64_vector)}};
    if (name == "Concat") return {{"tensorNum", required(Type::int64)}, {"dim", required(Type::int64)}};
    if (name == "Stack") return {{"tensorNum", required(Type::int64)}, {"dim", required(Type::int64)}};
    if (name == "SplitWithSize") return {{"splitSize", required(Type::int64_vector)}, {"dim", required(Type::int64)}};
    if (name == "SliceV2") return {{"begins", required(Type::int64_vector)}, {"ends", required(Type::int64_vector)}, {"steps", required(Type::int64_vector)}, {"axes", required(Type::int64_vector)}};
    if (name == "StridedSliceAssign") return {{"begins", required(Type::int64_vector)}, {"ends", required(Type::int64_vector)}, {"steps", required(Type::int64_vector)}, {"axes", required(Type::int64_vector)}};
    if (name == "StridedSliceAssignV2") return {{"begins", required(Type::int64_vector)}, {"ends", required(Type::int64_vector)}, {"steps", required(Type::int64_vector)}, {"axes", required(Type::int64_vector)}};
    if (name == "Range") return {{"start", required(Type::int64)}, {"end", required(Type::int64)}, {"step", required(Type::int64)}};
    if (name == "LeakyReLU") return {{"negativeSlope", required(Type::float64)}, {"selfIsResult", required(Type::boolean)}};
    if (name == "LeakyReLUBackward") return {{"negativeSlope", required(Type::float64)}, {"selfIsResult", required(Type::boolean)}};
    if (name == "Dropout") return {{"p", required(Type::float64)}, {"train", required(Type::boolean)}, {"seed", required(Type::int64)}, {"offset", required(Type::int64)}};
    if (name == "DropoutBackward") return {{"scale", required(Type::float64)}};
    if (name == "EmbeddingBackward") return {{"numEmbeddings", required(Type::int64)}, {"paddingIdx", required(Type::int64)}, {"scaleGradByFreq", required(Type::boolean)}};
    if (name == "NanToNum") return {{"nan", required(Type::float64)}, {"posinf", required(Type::float64)}, {"neginf", required(Type::float64)}};
    if (name == "FlashAttention") return {{"scale", required(Type::float64)}, {"keepProb", required(Type::float64)}, {"preToken", required(Type::int64)}, {"nextToken", required(Type::int64)}, {"headNum", required(Type::int64)}, {"inputLayout", required(Type::int64_vector)}, {"innerPrecise", required(Type::int64)}, {"sparseMode", required(Type::int64)}, {"psetype", required(Type::int64)}, {"prefix", required(Type::int64_vector)}, {"actualSeqQLen", defaulted(acl_data::AclDataValue::int64_vector({}))}, {"actualSeqKvLen", defaulted(acl_data::AclDataValue::int64_vector({}))}, {"qStartIdx", required(Type::int64_vector)}, {"kvStartIdx", required(Type::int64_vector)}, {"hasRealshift", required(Type::boolean)}, {"hasDropmask", required(Type::boolean)}, {"hasPaddingmask", required(Type::boolean)}, {"hasAttentmask", required(Type::boolean)}};
    if (name == "FlashAttentionBackward") return {{"scale", required(Type::float64)}, {"keepProb", required(Type::float64)}, {"preToken", required(Type::int64)}, {"nextToken", required(Type::int64)}, {"headNum", required(Type::int64)}, {"inputLayout", required(Type::int64_vector)}, {"innerPrecise", required(Type::int64)}, {"sparseMode", required(Type::int64)}, {"psetype", required(Type::int64)}, {"prefix", required(Type::int64_vector)}, {"actualSeqQLen", defaulted(acl_data::AclDataValue::int64_vector({}))}, {"actualSeqKvLen", defaulted(acl_data::AclDataValue::int64_vector({}))}, {"qStartIdx", required(Type::int64_vector)}, {"kvStartIdx", required(Type::int64_vector)}, {"hasRealshift", required(Type::boolean)}, {"hasDropmask", required(Type::boolean)}, {"hasPaddingmask", required(Type::boolean)}, {"hasAttentmask", required(Type::boolean)}};
    if (name == "PromptFlashAttention") return {{"scale", required(Type::float64)}, {"headNum", required(Type::int64)}, {"causal", defaulted(acl_data::AclDataValue::bool_value_of(true))}, {"keyValueHeadNum", defaulted(acl_data::AclDataValue::int64_value(0))}, {"sparseMode", defaulted(acl_data::AclDataValue::int64_value(0))}, {"innerPrecise", defaulted(acl_data::AclDataValue::int64_value(0))}};
    if (name == "FusedInferAttention") return {{"scale", required(Type::float64)}, {"headNum", required(Type::int64)}, {"keyValueHeadNum", required(Type::int64)}, {"sparseMode", defaulted(acl_data::AclDataValue::int64_value(0))}, {"innerPrecise", defaulted(acl_data::AclDataValue::int64_value(1))}, {"preToken", defaulted(acl_data::AclDataValue::int64_value(2147483647))}, {"nextToken", defaulted(acl_data::AclDataValue::int64_value(2147483647))}, {"inputLayout", defaulted(acl_data::AclDataValue::int64_vector({66, 78, 83, 68}))}, {"hasPse", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"hasAttenMask", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"blockSize", defaulted(acl_data::AclDataValue::int64_value(0))}, {"hasBlockTable", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"kvAxis", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"actualSeqLengths", defaulted(acl_data::AclDataValue::int64_vector({}))}, {"actualSeqLengthsKv", defaulted(acl_data::AclDataValue::int64_vector({}))}};
    if (name == "LightningIndexer") return {{"sparseCount", defaulted(acl_data::AclDataValue::int64_value(512))}, {"sparseMode", defaulted(acl_data::AclDataValue::int64_value(3))}, {"preTokens", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"nextTokens", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"returnValues", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"layoutQuery", required(Type::int64_vector)}, {"layoutKey", required(Type::int64_vector)}, {"hasBlockTable", defaulted(acl_data::AclDataValue::bool_value_of(true))}, {"hasDepToken", defaulted(acl_data::AclDataValue::bool_value_of(false))}};
    if (name == "SparseFlashAttention") return {{"scale", required(Type::float64)}, {"sparseBlockSize", defaulted(acl_data::AclDataValue::int64_value(4))}, {"sparseMode", defaulted(acl_data::AclDataValue::int64_value(3))}, {"preTokens", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"nextTokens", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"attentionMode", defaulted(acl_data::AclDataValue::int64_value(2))}, {"returnSoftmaxLse", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"layoutQuery", required(Type::int64_vector)}, {"layoutKv", required(Type::int64_vector)}, {"hasBlockTable", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"hasQueryRope", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"hasKeyRope", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"hasDepToken", defaulted(acl_data::AclDataValue::bool_value_of(false))}};
    if (name == "IncreFlashAttention") return {{"scale", required(Type::float64)}, {"headNum", required(Type::int64)}, {"keyValueHeadNum", required(Type::int64)}, {"inputLayout", required(Type::int64_vector)}, {"innerPrecise", required(Type::int64)}, {"blockSize", defaulted(acl_data::AclDataValue::int64_value(0))}, {"hasBlockTable", defaulted(acl_data::AclDataValue::bool_value_of(false))}, {"kvAxis", defaulted(acl_data::AclDataValue::int64_value(-1))}, {"actualSeqLengths", defaulted(acl_data::AclDataValue::int64_vector({}))}};
    if (name == "KVCacheMemcpy") return {{"blockSize", required(Type::int64)}, {"slots", required(Type::int64_vector)}};
    if (name == "Roll") return {{"shifts", required(Type::int64_vector)}, {"dims", required(Type::int64_vector)}};
    if (name == "MatMul") return {{"mode", required(Type::int64)}, {"cube_math_type", required(Type::int64)}};
    if (name == "BatchMatMul") return {{"mode", required(Type::int64)}, {"cube_math_type", required(Type::int64)}};
    if (name == "Unary") return {{"operation", required(Type::int64_vector)}};
    if (name == "TruthReduce") return {{"axes", required(Type::int64_vector)}, {"keepdims", required(Type::boolean)}, {"reduce_all", required(Type::boolean)}};
    if (name == "Sort") return {{"stable", required(Type::boolean)}, {"dim", required(Type::int64)}, {"descending", required(Type::boolean)}};
    if (name == "Multinomial") return {{"num_samples", required(Type::int64)}, {"replacement", required(Type::boolean)}};
    acl_data::internal_error("ACL runner has no attribute schema: " + name); return {};
}
template<class Runner>
void assign_acl_code_attributes(Runner& op, const acl_data::AclDecodedData& decoded) {
    const auto& name=decoded.op;
    const auto& fields=decoded.fields;
    if (op.name != name && !(name == "Unary" && op.name == "unary") &&
        !(name == "TruthReduce" && (op.name == "All" || op.name == "Any")) &&
        !(name == "SpatialPad" && op.name == "ReflectionPad2d") &&
        !(name == "SpatialPadBackward" && op.name == "ReflectionPad3dBackward"))
        acl_data::internal_error("attribute schema does not belong to actual runner: " + op.name + " / " + name);

    if (name == "Gelu" || name == "GeluBackward") {
        const auto approximate = fields.at("approximate").int_value;
        if (approximate != 0 && approximate != 1)
            acl_data::user_error("GELU approximation must be 0 (none) or 1 (tanh)");
        auto attr=std::unique_ptr<GeluAttr>(new GeluAttr());
        attr->approximate=approximate;
        op.op_attr=std::move(attr);
        op.jt_name=name == "Gelu" ? "gelu" : "gelubackward";
        return;
    }
    if (name == "SwiGlu" || name == "SwiGluBackward") {
        acl_set_swiglu_dim(op, fields.at("dim").int_value, 0);
        op.jt_name = name == "SwiGlu" ? "swiglu" : "swiglubackward";
        return;
    }
    if (name == "Softmax") {
        auto attr=std::unique_ptr<SoftmaxAttr>(new SoftmaxAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="softmax";
        return;
    }
    if (name == "SoftmaxBackward") {
        auto attr=std::unique_ptr<SoftmaxAttr>(new SoftmaxAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="softmax";
        return;
    }
    if (name == "LogSoftmax" || name == "LogSoftmaxBackward") {
        auto attr=std::unique_ptr<SoftmaxAttr>(new SoftmaxAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "LogSoftmax" ? "logsoftmax" : "logsoftmaxbackward";
        return;
    }
    if (name == "IndexSelect" || name == "IndexSelectBackward") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "IndexSelect" ? "index_select" : "index_select_backward";
        return;
    }
    if (name == "ConstantPadNd") {
        acl_set_pad_nd(op, fields.at("pads").int_values, fields.at("value").float_value, 0);
        op.jt_name="constant_pad_nd";
        return;
    }
    if (name == "Triu" || name == "Tril" || name == "Diag") {
        auto attr=std::unique_ptr<TriuAttr>(new TriuAttr());
        attr->diagonal = fields.at("diagonal").int_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "Triu" ? "triu" : (name == "Tril" ? "tril" : "diag");
        return;
    }
    if (name == "Cummin" || name == "Cummax") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "Cummin" ? "cummin" : "cummax";
        return;
    }
    if (name == "Histc") {
        auto attr=std::unique_ptr<HistcAttr>(new HistcAttr());
        attr->bins = fields.at("bins").int_value;
        attr->minVal = fields.at("minVal").float_value;
        attr->maxVal = fields.at("maxVal").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="histc";
        return;
    }
    if (name == "Atan2") {
        op.jt_name="atan2";
        return;
    }
    if (name == "LogAddExp") {
        op.jt_name="logaddexp";
        return;
    }
    if (name == "ClampScalar") {
        auto attr = std::unique_ptr<ClampScalarAttr>(new ClampScalarAttr());
        attr->minVal = fields.at("minVal").float_value;
        attr->maxVal = fields.at("maxVal").float_value;
        attr->hasMin = fields.at("hasMin").bool_value;
        attr->hasMax = fields.at("hasMax").bool_value;
        op.op_attr = std::move(attr);
        op.jt_name = "clamp_scalar";
        return;
    }
    if (name == "Hardtanh" || name == "HardtanhBackward") {
        auto attr = std::unique_ptr<HardtanhAttr>(new HardtanhAttr());
        attr->minVal = fields.at("minVal").float_value;
        attr->maxVal = fields.at("maxVal").float_value;
        op.op_attr = std::move(attr);
        op.jt_name = (name == "Hardtanh") ? "hardtanh" : "hardtanh_backward";
        return;
    }
    if (name == "Softplus" || name == "SoftplusBackward") {
        auto attr = std::unique_ptr<SoftplusAttr>(new SoftplusAttr());
        attr->beta = fields.at("beta").float_value;
        attr->threshold = fields.at("threshold").float_value;
        op.op_attr = std::move(attr);
        op.jt_name = (name == "Softplus") ? "softplus" : "softplus_backward";
        return;
    }
    if (name == "Elu" || name == "EluBackward") {
        auto attr = std::unique_ptr<EluAttr>(new EluAttr());
        attr->alpha = fields.at("alpha").float_value;
        attr->scale = fields.at("scale").float_value;
        attr->inputScale = fields.at("inputScale").float_value;
        attr->isResult = fields.at("isResult").bool_value;
        op.op_attr = std::move(attr);
        op.jt_name = (name == "Elu") ? "elu" : "elu_backward";
        return;
    }
    if (name == "Celu") {
        auto attr = std::unique_ptr<CeluAttr>(new CeluAttr());
        attr->alpha = fields.at("alpha").float_value;
        op.op_attr = std::move(attr);
        op.jt_name = "celu";
        return;
    }
    if (name == "Glu" || name == "GluBackward") {
        auto attr = std::unique_ptr<GluAttr>(new GluAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr = std::move(attr);
        op.jt_name = (name == "Glu") ? "glu" : "glu_backward";
        return;
    }
    if (name == "BinaryCrossEntropy" || name == "BinaryCrossEntropyBackward"
        || name == "BinaryCrossEntropyWithLogits" || name == "BinaryCrossEntropyWithLogitsBackward"
        || name == "SmoothL1Loss" || name == "SmoothL1LossBackward"
        || name == "NLLLoss" || name == "NLLLossBackward"
        || name == "CrossEntropyNLL" || name == "CrossEntropyNLLBackward") {
        auto attr = std::unique_ptr<LossReductionAttr>(new LossReductionAttr());
        attr->reduction = fields.at("reduction").int_value;
        attr->beta = fields.at("beta").float_value;
        attr->ignoreIndex = fields.at("ignoreIndex").int_value;
        attr->hasWeight = fields.at("hasWeight").bool_value;
        attr->hasPosWeight = fields.at("hasPosWeight").bool_value;
        op.op_attr = std::move(attr);
        op.jt_name = name;
        return;
    }
    if (name == "LogSumExp" || name == "Std" || name == "VarCorrection") {
        auto attr = std::unique_ptr<StatReduceAttr>(new StatReduceAttr());
        attr->dims = fields.at("dims").int_values;
        attr->correction = fields.at("correction").int_value;
        attr->keepdim = fields.at("keepdim").bool_value;
        op.op_attr = std::move(attr);
        op.jt_name = name;
        return;
    }
    if (name == "Median") {
        op.jt_name="median";
        return;
    }
    if (name == "Argsort") {
        auto attr=std::unique_ptr<ArgsortAttr>(new ArgsortAttr());
        attr->dim = fields.at("dim").int_value;
        attr->descending = fields.at("descending").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="argsort";
        return;
    }
    if (name == "Kthvalue") {
        auto attr=std::unique_ptr<KthvalueAttr>(new KthvalueAttr());
        attr->k = fields.at("k").int_value;
        attr->dim = fields.at("dim").int_value;
        attr->keepdim = fields.at("keepdim").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="kthvalue";
        return;
    }
    if (name == "MedianDim") {
        auto attr=std::unique_ptr<MedianAttr>(new MedianAttr());
        attr->dim = fields.at("dim").int_value;
        attr->keepdim = fields.at("keepdim").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="median_dim";
        return;
    }
    if (name == "SearchSorted") {
        auto attr=std::unique_ptr<SearchSortedAttr>(new SearchSortedAttr());
        attr->outInt32 = fields.at("outInt32").bool_value;
        attr->right = fields.at("right").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="searchsorted";
        return;
    }
    if (name == "Unique2") {
        auto attr=std::unique_ptr<Unique2Attr>(new Unique2Attr());
        attr->sorted = fields.at("sorted").bool_value;
        attr->returnInverse = fields.at("returnInverse").bool_value;
        attr->returnCounts = fields.at("returnCounts").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="unique2";
        return;
    }
    if (name == "GridSampler2D" || name == "GridSampler2DBackward") {
        auto attr=std::unique_ptr<GridSampler2DAttr>(new GridSampler2DAttr());
        attr->interpolationMode = fields.at("interpolationMode").int_value;
        attr->paddingMode = fields.at("paddingMode").int_value;
        attr->alignCorners = fields.at("alignCorners").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "GridSampler2D" ? "grid_sampler2d" : "grid_sampler2d_backward";
        return;
    }
    if (name == "SpatialPad" || name == "SpatialPadBackward") {
        auto attr=std::unique_ptr<SpatialPadAttr>(new SpatialPadAttr());
        attr->padding = fields.at("padding").int_values;
        attr->mode = fields.at("mode").int_value;
        attr->dims = fields.at("dims").int_value;
        const bool bwd = (name == "SpatialPadBackward");
        if (attr->mode == 0) {
            op.name = attr->dims == 1 ? (bwd ? "ReflectionPad1dBackward" : "ReflectionPad1d")
                    : (attr->dims == 2 ? "ReflectionPad2d"
                    : (bwd ? "ReflectionPad3dBackward" : "ReflectionPad3d"));
        } else if (attr->mode == 1) {
            op.name = attr->dims == 1 ? (bwd ? "ReplicationPad1dBackward" : "ReplicationPad1d")
                    : (attr->dims == 2 ? "ReplicationPad2d"
                    : (bwd ? "ReplicationPad3dBackward" : "ReplicationPad3d"));
        } else {
            op.name = attr->dims == 2 ? (bwd ? "CircularPad2dBackward" : "CircularPad2d")
                    : (bwd ? "CircularPad3dBackward" : "CircularPad3d");
        }
        op.op_attr=std::move(attr);
        op.jt_name = bwd ? "spatial_pad_backward" : "spatial_pad";
        return;
    }
    if (name == "ConvTranspose2dBackward") {
        auto attr=std::unique_ptr<ConvAttr>(new ConvAttr());
        attr->convStrides = fields.at("convStrides").int_values;
        attr->convPads = fields.at("convPads").int_values;
        attr->convDilations = fields.at("convDilations").int_values;
        attr->group = fields.at("group").int_value;
        attr->convOutPads = fields.at("convOutPads").int_values;
        attr->is_transposed = true;
        acl_set_cube(op, fields.at("cube_math_type").int_value, 0);
        op.op_attr=std::move(attr);
        op.jt_name="conv_transpose2d_backward";
        return;
    }
    if (name == "Avgpool3d" || name == "Avgpool3dBackward" || name == "Maxpool3d" || name == "Maxpool3dBackward") {
        auto attr=std::unique_ptr<PoolAttr>(new PoolAttr());
        attr->kernel_size = fields.at("kernel_size").int_values;
        attr->poolStrides = fields.at("poolStrides").int_values;
        attr->poolPads = fields.at("poolPads").int_values;
        attr->poolDilations = fields.at("poolDilations").int_values;
        attr->poolCeil = fields.at("poolCeil").bool_value;
        attr->countIncludePad = fields.at("countIncludePad").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name = name == "Avgpool3d" ? "avgpool3d"
                   : name == "Avgpool3dBackward" ? "avgpool3dbackward"
                   : name == "Maxpool3d" ? "maxpool3d" : "maxpool3dbackward";
        return;
    }
    if (name == "UpsampleBilinear2dBackward") {
        auto attr=std::unique_ptr<UpsampleBilinear2dAttr>(new UpsampleBilinear2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        attr->inputSize = fields.at("inputSize").int_values;
        attr->alignCorners = fields.at("alignCorners").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="upsample_bilinear2d_backward";
        return;
    }
    if (name == "Flip") {
        auto attr=std::unique_ptr<ReduceAttr>(new ReduceAttr());
        attr->axes = fields.at("axes").int_values;
        attr->prod_dim=attr->axes.size();
        attr->keepdims=false;
        op.op_attr=std::move(attr);
        op.jt_name="flip";
        return;
    }
    if (name == "Transpose") {
        auto attr=std::unique_ptr<ReduceAttr>(new ReduceAttr());
        attr->axes = fields.at("axes").int_values;
        attr->prod_dim=attr->axes.size();
        attr->keepdims=false;
        op.op_attr=std::move(attr);
        op.jt_name="transpose";
        return;
    }
    if (name == "Cumsum") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="cumsum";
        return;
    }
    if (name == "Gather") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="gather";
        return;
    }
    if (name == "GatherV2") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="gather_v2";
        return;
    }
    if (name == "IndexCopy") {
        auto attr=std::unique_ptr<GatherAttr>(new GatherAttr());
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="indexcopy";
        return;
    }
    if (name == "Scatter") {
        auto attr=std::unique_ptr<ScatterAttr>(new ScatterAttr());
        attr->axis = fields.at("axis").int_value;
        attr->reduction = fields.at("reduction").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="scatter";
        return;
    }
    if (name == "Conv2d") {
        auto attr=std::unique_ptr<ConvAttr>(new ConvAttr());
        attr->convStrides = fields.at("convStrides").int_values;
        attr->convPads = fields.at("convPads").int_values;
        attr->convDilations = fields.at("convDilations").int_values;
        attr->group = fields.at("group").int_value;
        attr->convOutPads = fields.at("convOutPads").int_values;
        attr->is_transposed = fields.at("is_transposed").bool_value;
        acl_set_cube(op, fields.at("cube_math_type").int_value, 0);
        op.op_attr=std::move(attr);
        op.jt_name="conv2d";
        return;
    }
    if (name == "Conv2dBackward") {
        auto attr=std::unique_ptr<ConvAttr>(new ConvAttr());
        attr->convStrides = fields.at("convStrides").int_values;
        attr->convPads = fields.at("convPads").int_values;
        attr->convDilations = fields.at("convDilations").int_values;
        attr->group = fields.at("group").int_value;
        attr->convOutPads = fields.at("convOutPads").int_values;
        acl_set_cube(op, fields.at("cube_math_type").int_value, 0);
        op.op_attr=std::move(attr);
        op.jt_name="conv2dbackward";
        return;
    }
    if (name == "BatchNorm") {
        auto attr=std::unique_ptr<BatchNormAttr>(new BatchNormAttr());
        attr->is_train = fields.at("is_train").bool_value;
        attr->momentum = fields.at("momentum").float_value;
        attr->eps = fields.at("eps").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="batchnorm";
        return;
    }
    if (name == "BatchNormBackward") {
        auto attr=std::unique_ptr<BatchNormAttr>(new BatchNormAttr());
        attr->is_train = fields.at("is_train").bool_value;
        attr->momentum = fields.at("momentum").float_value;
        attr->eps = fields.at("eps").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="batchnormbackward";
        return;
    }
    if (name == "LayerNorm") {
        auto attr=std::unique_ptr<LayerNormAttr>(new LayerNormAttr());
        attr->eps = fields.at("eps").float_value;
        attr->normalizedShape = fields.at("normalizedShape").int_values;
        attr->size=attr->normalizedShape.size();
        op.op_attr=std::move(attr);
        op.jt_name="layernorm";
        return;
    }
    if (name == "LayerNormBackward") {
        auto attr=std::unique_ptr<LayerNormAttr>(new LayerNormAttr());
        attr->eps = fields.at("eps").float_value;
        attr->normalizedShape = fields.at("normalizedShape").int_values;
        attr->size=attr->normalizedShape.size();
        op.op_attr=std::move(attr);
        op.jt_name="layernormbackward";
        return;
    }
    if (name == "GroupNorm") {
        auto attr=std::unique_ptr<GroupNormAttr>(new GroupNormAttr());
        attr->batch = fields.at("batch").int_value;
        attr->channels = fields.at("channels").int_value;
        attr->spatialSize = fields.at("spatialSize").int_value;
        attr->groups = fields.at("groups").int_value;
        attr->eps = fields.at("eps").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="groupnorm";
        return;
    }
    if (name == "GroupNormBackward") {
        auto attr=std::unique_ptr<GroupNormAttr>(new GroupNormAttr());
        attr->batch = fields.at("batch").int_value;
        attr->channels = fields.at("channels").int_value;
        attr->spatialSize = fields.at("spatialSize").int_value;
        attr->groups = fields.at("groups").int_value;
        attr->eps = fields.at("eps").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="groupnorm";
        return;
    }
    if (name == "RmsNorm") {
        auto attr=std::unique_ptr<RmsNormAttr>(new RmsNormAttr());
        attr->eps = fields.at("eps").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="rmsnorm";
        return;
    }
    if (name == "AdaptiveAvgPool2d") {
        auto attr=std::unique_ptr<AdaptiveAvgPool2dAttr>(new AdaptiveAvgPool2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        if (attr->outputSize.size() != 2 || attr->outputSize[0] <= 0 || attr->outputSize[1] <= 0)
            acl_data::user_error("adaptive average pooling requires two positive output dimensions");
        op.op_attr=std::move(attr);
        op.jt_name="adaptive_avg_pool2d";
        return;
    }
    if (name == "AdaptiveAvgPool2dBackward") {
        op.jt_name="adaptive_avg_pool2d_backward";
        return;
    }
    if (name == "Maxpool") {
        auto attr=std::unique_ptr<PoolAttr>(new PoolAttr());
        attr->kernel_size = fields.at("kernel_size").int_values;
        attr->poolStrides = fields.at("poolStrides").int_values;
        attr->poolPads = fields.at("poolPads").int_values;
        attr->poolDilations = fields.at("poolDilations").int_values;
        attr->poolCeil = fields.at("poolCeil").bool_value;
        attr->countIncludePad = fields.at("countIncludePad").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="maxpool";
        return;
    }
    if (name == "Avgpool") {
        auto attr=std::unique_ptr<PoolAttr>(new PoolAttr());
        attr->kernel_size = fields.at("kernel_size").int_values;
        attr->poolStrides = fields.at("poolStrides").int_values;
        attr->poolPads = fields.at("poolPads").int_values;
        attr->poolDilations = fields.at("poolDilations").int_values;
        attr->poolCeil = fields.at("poolCeil").bool_value;
        attr->countIncludePad = fields.at("countIncludePad").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="avgpool";
        return;
    }
    if (name == "MaxpoolBackward") {
        auto attr=std::unique_ptr<PoolAttr>(new PoolAttr());
        attr->kernel_size = fields.at("kernel_size").int_values;
        attr->poolStrides = fields.at("poolStrides").int_values;
        attr->poolPads = fields.at("poolPads").int_values;
        attr->poolDilations = fields.at("poolDilations").int_values;
        attr->poolCeil = fields.at("poolCeil").bool_value;
        attr->countIncludePad = fields.at("countIncludePad").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="maxpoolbackward";
        return;
    }
    if (name == "AvgpoolBackward") {
        auto attr=std::unique_ptr<PoolAttr>(new PoolAttr());
        attr->kernel_size = fields.at("kernel_size").int_values;
        attr->poolStrides = fields.at("poolStrides").int_values;
        attr->poolPads = fields.at("poolPads").int_values;
        attr->poolDilations = fields.at("poolDilations").int_values;
        attr->poolCeil = fields.at("poolCeil").bool_value;
        attr->countIncludePad = fields.at("countIncludePad").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="avgpoolbackward";
        return;
    }
    if (name == "UpsampleNearest2d") {
        auto attr=std::unique_ptr<UpsampleNearest2dAttr>(new UpsampleNearest2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        attr->inputSize = fields.at("inputSize").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="upsample_nearest2d";
        return;
    }
    if (name == "UpsampleBicubic2d") {
        auto attr=std::unique_ptr<UpsampleNearest2dAttr>(new UpsampleNearest2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        attr->inputSize = fields.at("inputSize").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="upsample_bicubic2d";
        return;
    }
    if (name == "UpsampleBilinear2d") {
        auto attr=std::unique_ptr<UpsampleBilinear2dAttr>(new UpsampleBilinear2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        attr->inputSize = fields.at("inputSize").int_values;
        attr->alignCorners = fields.at("alignCorners").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="upsample_bilinear2d";
        return;
    }
    if (name == "UpsampleNearest2dBackward") {
        auto attr=std::unique_ptr<UpsampleNearest2dAttr>(new UpsampleNearest2dAttr());
        attr->outputSize = fields.at("outputSize").int_values;
        attr->inputSize = fields.at("inputSize").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="upsample_nearest2d";
        return;
    }
    if (name == "Concat") {
        auto attr=std::unique_ptr<ConcatAttr>(new ConcatAttr());
        attr->tensorNum = fields.at("tensorNum").int_value;
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="concat";
        return;
    }
    if (name == "Stack") {
        auto attr=std::unique_ptr<ConcatAttr>(new ConcatAttr());
        attr->tensorNum = fields.at("tensorNum").int_value;
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="stack";
        return;
    }
    if (name == "SplitWithSize") {
        auto attr=std::unique_ptr<SplitWithSizeAttr>(new SplitWithSizeAttr());
        attr->splitSize = fields.at("splitSize").int_values;
        attr->dim = fields.at("dim").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="splitwithsize";
        return;
    }
    if (name == "SliceV2") {
        auto attr=std::unique_ptr<StrideAttr>(new StrideAttr());
        attr->begins = fields.at("begins").int_values;
        attr->ends = fields.at("ends").int_values;
        attr->steps = fields.at("steps").int_values;
        attr->axes = fields.at("axes").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="slicev2";
        return;
    }
    if (name == "StridedSliceAssign") {
        auto attr=std::unique_ptr<StrideAttr>(new StrideAttr());
        attr->begins = fields.at("begins").int_values;
        attr->ends = fields.at("ends").int_values;
        attr->steps = fields.at("steps").int_values;
        attr->axes = fields.at("axes").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="stridedsliceassign";
        return;
    }
    if (name == "StridedSliceAssignV2") {
        auto attr=std::unique_ptr<StrideAttr>(new StrideAttr());
        attr->begins = fields.at("begins").int_values;
        attr->ends = fields.at("ends").int_values;
        attr->steps = fields.at("steps").int_values;
        attr->axes = fields.at("axes").int_values;
        op.op_attr=std::move(attr);
        // The gradient variant zero-initializes the destination before writing
        // its slice. Keep this structural execution choice separate from data.
        if (op.jt_name != "stridedsliceassignv2_grad")
            op.jt_name="stridedsliceassignv2";
        return;
    }
    if (name == "Range") {
        auto attr=std::unique_ptr<RangeAttr>(new RangeAttr());
        attr->start = fields.at("start").int_value;
        attr->end = fields.at("end").int_value;
        attr->step = fields.at("step").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="range";
        return;
    }
    if (name == "LeakyReLU") {
        auto attr=std::unique_ptr<LeakyReluAttr>(new LeakyReluAttr());
        attr->negativeSlope = fields.at("negativeSlope").float_value;
        attr->selfIsResult = fields.at("selfIsResult").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="leakyrelu";
        return;
    }
    if (name == "LeakyReLUBackward") {
        auto attr=std::unique_ptr<LeakyReluAttr>(new LeakyReluAttr());
        attr->negativeSlope = fields.at("negativeSlope").float_value;
        attr->selfIsResult = fields.at("selfIsResult").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="leakyrelubackward";
        return;
    }
    if (name == "Dropout") {
        auto attr=std::unique_ptr<DropoutAttr>(new DropoutAttr());
        attr->p = fields.at("p").float_value;
        attr->train = fields.at("train").bool_value;
        attr->seed = fields.at("seed").int_value;
        attr->offset = fields.at("offset").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="dropout";
        return;
    }
    if (name == "DropoutBackward") {
        auto attr=std::unique_ptr<DropoutAttr>(new DropoutAttr());
        attr->scale = fields.at("scale").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="dropoutbackward";
        return;
    }
    if (name == "EmbeddingBackward") {
        auto attr=std::unique_ptr<EmbeddingAttr>(new EmbeddingAttr());
        attr->numEmbeddings = fields.at("numEmbeddings").int_value;
        attr->paddingIdx = fields.at("paddingIdx").int_value;
        attr->scaleGradByFreq = fields.at("scaleGradByFreq").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="embeddingbackward";
        return;
    }
    if (name == "NanToNum") {
        auto attr=std::unique_ptr<NanToNumAttr>(new NanToNumAttr());
        attr->nan = fields.at("nan").float_value;
        attr->posinf = fields.at("posinf").float_value;
        attr->neginf = fields.at("neginf").float_value;
        op.op_attr=std::move(attr);
        op.jt_name="NanToNum";
        return;
    }
    if (name == "FlashAttention") {
        auto attr=std::unique_ptr<FlashAttentionAttr>(new FlashAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->keepProb = fields.at("keepProb").float_value;
        attr->preToken = fields.at("preToken").int_value;
        attr->nextToken = fields.at("nextToken").int_value;
        attr->headNum = fields.at("headNum").int_value;
        attr->inputLayout = acl_code_text(fields.at("inputLayout"), true);
        attr->innerPrecise = fields.at("innerPrecise").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->psetype = fields.at("psetype").int_value;
        attr->prefix = fields.at("prefix").int_values;
        attr->actualSeqQLen = fields.at("actualSeqQLen").int_values;
        attr->actualSeqKvLen = fields.at("actualSeqKvLen").int_values;
        attr->qStartIdx = fields.at("qStartIdx").int_values;
        attr->kvStartIdx = fields.at("kvStartIdx").int_values;
        attr->hasRealshift = fields.at("hasRealshift").bool_value;
        attr->hasDropmask = fields.at("hasDropmask").bool_value;
        attr->hasPaddingmask = fields.at("hasPaddingmask").bool_value;
        attr->hasAttentmask = fields.at("hasAttentmask").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="flashattention";
        return;
    }
    if (name == "FlashAttentionBackward") {
        auto attr=std::unique_ptr<FlashAttentionAttr>(new FlashAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->keepProb = fields.at("keepProb").float_value;
        attr->preToken = fields.at("preToken").int_value;
        attr->nextToken = fields.at("nextToken").int_value;
        attr->headNum = fields.at("headNum").int_value;
        attr->inputLayout = acl_code_text(fields.at("inputLayout"), true);
        attr->innerPrecise = fields.at("innerPrecise").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->psetype = fields.at("psetype").int_value;
        attr->prefix = fields.at("prefix").int_values;
        attr->actualSeqQLen = fields.at("actualSeqQLen").int_values;
        attr->actualSeqKvLen = fields.at("actualSeqKvLen").int_values;
        attr->qStartIdx = fields.at("qStartIdx").int_values;
        attr->kvStartIdx = fields.at("kvStartIdx").int_values;
        attr->hasRealshift = fields.at("hasRealshift").bool_value;
        attr->hasDropmask = fields.at("hasDropmask").bool_value;
        attr->hasPaddingmask = fields.at("hasPaddingmask").bool_value;
        attr->hasAttentmask = fields.at("hasAttentmask").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="flashattentionbackward";
        return;
    }
    if (name == "PromptFlashAttention") {
        auto attr=std::unique_ptr<PromptFlashAttentionAttr>(new PromptFlashAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->headNum = fields.at("headNum").int_value;
        attr->causal = fields.at("causal").bool_value;
        attr->keyValueHeadNum = fields.at("keyValueHeadNum").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->innerPrecise = fields.at("innerPrecise").int_value;
        op.op_attr=std::move(attr);
        op.jt_name="promptflashattention";
        return;
    }
    if (name == "FusedInferAttention") {
        auto attr=std::unique_ptr<FusedInferAttentionAttr>(new FusedInferAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->headNum = fields.at("headNum").int_value;
        attr->keyValueHeadNum = fields.at("keyValueHeadNum").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->innerPrecise = fields.at("innerPrecise").int_value;
        attr->preToken = fields.at("preToken").int_value;
        attr->nextToken = fields.at("nextToken").int_value;
        attr->inputLayout = acl_code_text(fields.at("inputLayout"), true);
        attr->hasPse = fields.at("hasPse").bool_value;
        attr->hasAttenMask = fields.at("hasAttenMask").bool_value;
        auto bs_it = fields.find("blockSize");
        if (bs_it != fields.end()) attr->blockSize = bs_it->second.int_value;
        auto hbt_it = fields.find("hasBlockTable");
        if (hbt_it != fields.end()) attr->hasBlockTable = hbt_it->second.bool_value;
        auto kva_it = fields.find("kvAxis");
        if (kva_it != fields.end()) attr->kvAxis = kva_it->second.int_value;
        auto seq_q_it = fields.find("actualSeqLengths");
        if (seq_q_it != fields.end()) attr->actualSeqLengths = seq_q_it->second.int_values;
        auto seq_kv_it = fields.find("actualSeqLengthsKv");
        if (seq_kv_it != fields.end()) attr->actualSeqLengthsKv = seq_kv_it->second.int_values;
        op.op_attr=std::move(attr);
        op.jt_name="fusedinferattention";
        return;
    }
    if (name == "LightningIndexer") {
        auto attr=std::unique_ptr<LightningIndexerAttr>(new LightningIndexerAttr());
        attr->sparseCount = fields.at("sparseCount").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->preTokens = fields.at("preTokens").int_value;
        attr->nextTokens = fields.at("nextTokens").int_value;
        attr->returnValues = fields.at("returnValues").bool_value;
        attr->layoutQuery = acl_code_text(fields.at("layoutQuery"), true);
        attr->layoutKey = acl_code_text(fields.at("layoutKey"), true);
        attr->hasBlockTable = fields.at("hasBlockTable").bool_value;
        attr->hasDepToken = fields.at("hasDepToken").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="lightningindexer";
        return;
    }
    if (name == "SparseFlashAttention") {
        auto attr=std::unique_ptr<SparseFlashAttentionAttr>(new SparseFlashAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->sparseBlockSize = fields.at("sparseBlockSize").int_value;
        attr->sparseMode = fields.at("sparseMode").int_value;
        attr->preTokens = fields.at("preTokens").int_value;
        attr->nextTokens = fields.at("nextTokens").int_value;
        attr->attentionMode = fields.at("attentionMode").int_value;
        attr->returnSoftmaxLse = fields.at("returnSoftmaxLse").bool_value;
        attr->layoutQuery = acl_code_text(fields.at("layoutQuery"), true);
        attr->layoutKv = acl_code_text(fields.at("layoutKv"), true);
        attr->hasBlockTable = fields.at("hasBlockTable").bool_value;
        attr->hasQueryRope = fields.at("hasQueryRope").bool_value;
        attr->hasKeyRope = fields.at("hasKeyRope").bool_value;
        attr->hasDepToken = fields.at("hasDepToken").bool_value;
        op.op_attr=std::move(attr);
        op.jt_name="sparseflashattention";
        return;
    }
    if (name == "IncreFlashAttention") {
        auto attr=std::unique_ptr<IncreFlashAttentionAttr>(new IncreFlashAttentionAttr());
        attr->scale = fields.at("scale").float_value;
        attr->headNum = fields.at("headNum").int_value;
        attr->keyValueHeadNum = fields.at("keyValueHeadNum").int_value;
        attr->inputLayout = acl_code_text(fields.at("inputLayout"), true);
        attr->innerPrecise = fields.at("innerPrecise").int_value;
        attr->blockSize = fields.at("blockSize").int_value;
        attr->hasBlockTable = fields.at("hasBlockTable").bool_value;
        attr->kvAxis = fields.at("kvAxis").int_value;
        attr->actualSeqLengths = fields.at("actualSeqLengths").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="increflashattention";
        if (fields.at("hasBlockTable").bool_value) op.jt_name="paged_increflashattention";
        return;
    }
    if (name == "KVCacheMemcpy") {
        auto attr=std::unique_ptr<KVCacheMemcpyAttr>(new KVCacheMemcpyAttr());
        attr->blockSize = fields.at("blockSize").int_value;
        attr->slots = fields.at("slots").int_values;
        op.op_attr=std::move(attr);
        op.jt_name="kv_cache_memcpy";
        return;
    }
    if (name == "Roll") {
        op.jt_name="roll";
        acl_set_roll(op, fields.at("shifts").int_values, fields.at("dims").int_values, 0);
        return;
    }
    if (name == "Sort") {
        op.jt_name="sort";
        acl_set_sort(
            op,
            fields.at("stable").bool_value,
            fields.at("dim").int_value,
            fields.at("descending").bool_value,
            0);
        return;
    }
    if (name == "MatMul") {
        op.jt_name="matmul";
        auto mode=fields.at("mode").int_value;
        if (mode<0 || mode>2) acl_data::user_error("invalid matmul transpose mode");
        op.jt_name=mode==0 ? "matmul" : mode==1 ? "matmul_trans_1" : "matmul_trans_0";
        acl_set_cube(op, fields.at("cube_math_type").int_value, 0);
        return;
    }
    if (name == "BatchMatMul") {
        op.jt_name="batchmatmul";
        auto mode=fields.at("mode").int_value;
        if (mode<0 || mode>2) acl_data::user_error("invalid matmul transpose mode");
        op.jt_name=mode==0 ? "bmm" : mode==1 ? "bmm_trans_1" : "bmm_trans_0";
        acl_set_cube(op, fields.at("cube_math_type").int_value, 0);
        return;
    }
    if (name == "Unary") {
        op.jt_name="unary";
        op.name=acl_code_text(fields.at("operation"), false);
        return;
    }
    if (name == "TruthReduce") {
        auto attr=std::unique_ptr<ReduceAttr>(new ReduceAttr());
        attr->axes = fields.at("axes").int_values;
        attr->keepdims = fields.at("keepdims").bool_value;
        attr->prod_dim=attr->axes.size();
        op.op_attr=std::move(attr);
        bool all=fields.at("reduce_all").bool_value;
        acl_set_truth_reduce(op, all, 0);
        op.jt_name=all ? "all" : "any";
        return;
    }
    acl_data::internal_error("ACL runner has no attribute schema: " + name);
}
template<class Runner, class Map>
void apply_acl_code_attributes(Runner& op, const Map& data,
                               const string& prefix="acl_attr.", const string& schema_name="") {
    // The payload map is rebuilt but never changed between executions of the
    // same kernel, so decode once per distinct payload. The schema is built
    // inside the lambda so a memo hit skips that map construction as well.
    const string& name=schema_name.empty() ? op.name : schema_name;
    const auto& decoded=acl_data::decode_code_data_memoized(
        data, name, [&name] { return acl_code_attribute_schema(name); }, prefix);
    assign_acl_code_attributes(op, decoded);
}
} // namespace jittor
