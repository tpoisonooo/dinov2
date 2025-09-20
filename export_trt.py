import tensorrt as trt  # noqa
from loguru import logger as LOGGER
from typing import List
import json
import onnx
import onnx_graphsurgeon as gs
import sys

def add_dynamic_batch(onnx_model_path: str, output_model_path: str):
    # Load ONNX model
    graph = gs.import_onnx(onnx.load(onnx_model_path))

    # Update input shape
    # for input in graph.inputs:
    #     input.shape[0] = 8

    # Update 'Reshape' nodes (if they exist)
    # reshape_nodes = [node for node in graph.nodes if node.op == "Reshape"]
    # for node in reshape_nodes:
    #     # The batch dimension in the input shape is hard-coded to a static value in the original model.
    #     # To make the model work with our dynamic batch size, we can use a `-1`, which indicates that the
    #     # dimension should be automatically determined.
    #     for node_input in node.inputs:
    #         if hasattr(node_input, "values"):
    #             node_input.values[0] = -1

    # reshape_nodes = [node for node in graph.nodes if node.op == "Reshape"]
    real_input = None
    for node in graph.nodes:
        # The batch dimension in the input shape is hard-coded to a static value in the original model.
        # To make the model work with our dynamic batch size, we can use a `-1`, which indicates that the
        # dimension should be automatically determined.
        for node_input in node.inputs:
            if node_input.name == 'onnx::Cast_0':
                node_input.shape[0] = -1
                real_input = node_input
            # if hasattr(node_input, "values"):
            #     node_input.shape = [8,3,224,224]
                # node_input.values[0] = 8
        for node_output in node.outputs:
            print(f'output node: {node_output.name}')
            if node_output.name == '1610':
                node_output.shape = [-1, 768]
                import pdb
                pdb.set_trace()
                node_output.dtype = real_input.dtype
    # Save dynamic model
    onnx.save(gs.export_onnx(graph), output_model_path)

def export_dino(f_onnx:str, f_engine:str):
    tmp_onnx = '/tmp/dynamic.onnx'
    add_dynamic_batch(f_onnx, tmp_onnx)
    # tmp_onnx = f_onnx
    logger = trt.Logger(trt.Logger.INFO)
    logger.min_severity = trt.Logger.Severity.VERBOSE

    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS
    # config.max_workspace_size = self.args.workspace * 1 << 30
    # config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace << 30)  # fix TRT 8.4 deprecation notice
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(tmp_onnx):
        raise RuntimeError(f"failed to load ONNX file: {tmp_onnx}")

    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    outputs = [network.get_output(i) for i in range(network.num_outputs)]

    inp_name = None
    for inp in inputs:
        LOGGER.info(f'{tmp_onnx} input "{inp.name}" with shape{inp.shape} {inp.dtype}')
        inp_name = inp.name
    for out in outputs:
        LOGGER.info(f'{tmp_onnx} output "{out.name}" with shape{out.shape} {out.dtype}')

    import pdb
    pdb.set_trace()
    profile = builder.create_optimization_profile()
    profile.set_shape(inp_name, min=[1,3,224,224], opt=[1,3,224,224], max=[8,3,224,224])
    config.add_optimization_profile(profile)
    
    # profile = builder.create_optimization_profile();
    # profile.set_shape("foo", (3, 100, 200), (3, 150, 250), (3, 200, 300))
    # config.add_optimization_profile(profile)

    config.set_flag(trt.BuilderFlag.FP16)

    # tensort 10.11.x
    engine_bytes = builder.build_serialized_network(network, config)
    with open(f_engine, 'wb') as t:
        meta = json.dumps({"version":f_onnx, "min":[1,3,224,224], "opt":[1,3,224,224], "max":[8,3,224,224]})
        t.write(len(meta).to_bytes(4, byteorder="little", signed=True))
        t.write(meta.encode())
        t.write(engine_bytes)

export_dino(f_onnx=sys.argv[1],
           f_engine=sys.argv[2])
