import transformers

def setup_model_for_Llama3(
    llama3_model,
    method = "ABFT  "
):
    for param in llama3_model.parameters():
        param.requires_grad = False
    for layers in llama3_model.model.layers:
        layers.self_attn.q_proj.weight.requires_grad = True
        layers.self_attn.k_proj.weight.requires_grad = True
    if method == "E2E":
        llama3_model.lm_head.weight.requires_grad = True
    return llama3_model

def attention_parameter_locating_function_for_Llama3(
    model,
    layer_index
):
    return [model.model.layers[layer_index].self_attn.q_proj.weight, model.model.layers[layer_index].self_attn.k_proj.weight]


def setup_model_for_GPT2(
    gpt2_model,
    method = "ABFT"
):
    for param in gpt2_model.parameters():
        param.requires_grad = False
    for layers in gpt2_model.transformer.h:
        layers.attn.c_attn.weight.requires_grad = True
    if method == "E2E":
        gpt2_model.transformer.wte.weight.requires_grad = True
        gpt2_model.transformer.ln_f.weight.requires_grad = True
    return gpt2_model

def attention_parameter_locating_function_for_GPT2(
    model,
    layer_index
):
    return [model.transformer.h[layer_index].attn.c_attn.weight]


def setup_model_for_qwen(
    qwen_model
):
    for param in qwen_model.parameters():
        param.requires_grad = False
    for layers in qwen_model.model.layers:
        layers.self_attn.q_proj.weight.requires_grad = True
        layers.self_attn.k_proj.weight.requires_grad = True
    return qwen_model


def attention_parameter_locating_function_for_qwen(
    model,
    layer_index
):
    return [model.model.layers[layer_index].self_attn.q_proj.weight, model.model.layers[layer_index].self_attn.k_proj.weight]


def setup_model_for_falcon3(
    falcon3_model
):
    for param in falcon3_model.parameters():
        param.requires_grad = False
    for layers in falcon3_model.model.layers:
        layers.self_attn.q_proj.weight.requires_grad = True
        layers.self_attn.k_proj.weight.requires_grad = True
    return falcon3_model


def attention_parameter_locating_function_for_falcon3(
    model,
    layer_index
):
    return [model.model.layers[layer_index].self_attn.q_proj.weight, model.model.layers[layer_index].self_attn.k_proj.weight]


def get_target_modules(
    modelname
):
    dic = {
        "gpt2": ["q_proj", "k_proj"],
        "llama-3": ["q_proj", "k_proj"],
        "qwen":  ["q_proj", "k_proj"],
        "falcon3": ["q_proj", "k_proj"],
    }
    return dic[modelname]