# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

#
# clip paddle model generator
#
import numpy as np
from save_model import saveModel
import sys

def clip(name: str, x, min, max):
    import paddle
    paddle.enable_static()

    with paddle.static.program_guard(paddle.static.Program(), paddle.static.Program()):
        node_x = paddle.static.data(name='x', shape=x.shape, dtype='float32')
        if paddle.__version__ >= '2.0.0':
            out = paddle.clip(node_x, min=min, max=max)
        else:
            out = paddle.fluid.layers.clip(node_x, min=min, max=max)

        cpu = paddle.static.cpu_places(1)
        exe = paddle.static.Executor(cpu[0])
        # startup program will call initializer to initialize the parameters.
        exe.run(paddle.static.default_startup_program())

        outs = exe.run(
            feed={'x': x},
            fetch_list=[out])

        saveModel(name, exe, feed_vars=[node_x], fetchlist=[out], inputs=[x], outputs=[outs[0]], target_dir=sys.argv[1])

    return outs[0]


def clip_tensor_bounds(name, x, min_value, max_value, tensor_min, tensor_max):
    import paddle
    paddle.enable_static()

    with paddle.static.program_guard(paddle.static.Program(), paddle.static.Program()):
        node_x = paddle.static.data(name='x', shape=x.shape, dtype='float32')
        feed_vars = [node_x]
        inputs = [x]
        if tensor_min:
            node_min = paddle.static.data(name='mn', shape=[1], dtype='float32')
            feed_vars.append(node_min)
            inputs.append(np.array([min_value], dtype='float32'))
        else:
            node_min = min_value
        if tensor_max:
            node_max = paddle.static.data(name='mx', shape=[1], dtype='float32')
            feed_vars.append(node_max)
            inputs.append(np.array([max_value], dtype='float32'))
        else:
            node_max = max_value
        out = paddle.clip(node_x, min=node_min, max=node_max)
        exe = paddle.static.Executor(paddle.CPUPlace())
        exe.run(paddle.static.default_startup_program())
        outputs = exe.run(feed={var.name: value for var, value in zip(feed_vars, inputs)}, fetch_list=[out])
        saveModel(name, exe, feed_vars=feed_vars, fetchlist=[out], inputs=inputs, outputs=outputs,
                  target_dir=sys.argv[1])


def main():
    import paddle
    data = np.random.random([2, 3, 4]).astype('float32')
    min = 0
    max = 0.8

    clip("clip", data, min, max)
    if paddle.__version__ >= '2.0.0':
        data = np.array([-5, -1, 0.5, 2, 10], dtype='float32')
        clip_tensor_bounds("clip_tensor_bounds", data, -2.0, 3.0, True, True)
        clip_tensor_bounds("clip_tensor_min", data, -2.0, 3.0, True, False)
        clip_tensor_bounds("clip_tensor_max", data, -2.0, 3.0, False, True)


if __name__ == "__main__":
    main()
