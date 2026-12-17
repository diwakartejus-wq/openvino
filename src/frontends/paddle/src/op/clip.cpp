// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/paddle/node_context.hpp"
#include "openvino/opsets/opset6.hpp"
#include "openvino/opsets/opset10.hpp"

namespace ov::frontend::paddle::op {
NamedOutputs clip(const NodeContext& node) {
    auto data = node.get_input("X");
    if (!node.has_input("Min") && !node.has_input("Max")) {
        auto min = node.get_attribute<float>("min");
        auto max = node.get_attribute<float>("max");
        PADDLE_OP_CHECK(node, max >= min, "clip: max value must greater than min value!");
        return node.default_single_output_mapping({std::make_shared<ov::opset6::Clamp>(data, min, max)}, {"Out"});
    }

    const auto bound = [&](const std::string& input, const std::string& attribute) -> Output<Node> {
        if (node.has_input(input)) {
            auto scalar_shape = ov::opset6::Constant::create(element::i64, Shape{0}, std::vector<int64_t>{});
            auto scalar = std::make_shared<ov::opset6::Reshape>(node.get_input(input), scalar_shape, false);
            return std::make_shared<ov::opset6::ConvertLike>(scalar, data);
        }
        return ov::opset6::Constant::create(data.get_element_type(), Shape{}, {node.get_attribute<float>(attribute)});
    };
    auto lower = std::make_shared<ov::opset6::Maximum>(data, bound("Min", "min"));
    std::shared_ptr<Node> clipped = std::make_shared<ov::opset6::Minimum>(lower, bound("Max", "max"));
    if (data.get_element_type().is_real()) {
        // Preserve NaNs in X, as Paddle clip does.
        clipped = std::make_shared<ov::opset6::Select>(std::make_shared<ov::opset10::IsNaN>(data), data, clipped);
    }
    return node.default_single_output_mapping(clipped, {"Out"});
}
}  // namespace ov::frontend::paddle::op
