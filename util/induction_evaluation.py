import torch
from tqdm import tqdm

def find_tokenized_label_word(tokenizer, experimentor, prompt, pythia = False):
    tokenized_prompt_input_ids = tokenizer(prompt)['input_ids']
    fore_runner_loca = []
    label_words_loca = []
    if pythia:
        divider = experimentor.prompt_former._label_prefix[:-1]
    else:
        divider = ' ' + experimentor.prompt_former._label_prefix[:-1]
    tokenized_divider = tokenizer(divider)['input_ids']
    tokenized_divider = tokenized_divider[-2:]
    for i in range(len(tokenized_prompt_input_ids)):
        if tokenized_prompt_input_ids[i:i + len(tokenized_divider)] == tokenized_divider:
            fore_runner_loca.append(i + 1)
            label_words_loca.append(i + 2)
    return fore_runner_loca, label_words_loca

def step3_get_fl_feature_and_lastftol_attention(model, tokenizer, prompts_with_label, experimentor, pythia = False): # ([sample][layer][tokens][hidden_state], [sample][layer][head][K])
    with torch.no_grad():
        ret_attention = []
        for prompt in tqdm(prompts_with_label):
            forerunner_loca, labels_loca = find_tokenized_label_word(tokenizer, experimentor, prompt, pythia)
            extract_loca = []
            for i in range(len(forerunner_loca)):
                extract_loca.append(forerunner_loca[i])
                extract_loca.append(labels_loca[i])
            torch.cuda.empty_cache()
            tknzd_data = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
            result = model(tknzd_data, output_hidden_states = True, output_attentions=True)
            res_hidden_layer = []
            res_attention_layer = []
            for layer in range(len(result.hidden_states)):
                res_hidden_layer.append(result.hidden_states[layer][0][extract_loca].detach().cpu())
            for layer in range(len(result.attentions)):
                res_attention_head = []
                for head in range(len(result.attentions[layer][0])):
                    res_attention_head.append(result.attentions[layer][0][head][-2][extract_loca].detach().cpu())
                res_attention_layer.append(res_attention_head)
            ret_attention.append(res_attention_layer)
            del result
        return ret_attention

def get_induction_correctness_for_single_layer_and_single_sample(ICL_attention, experimentor, sample_index, layer):
    demo_indexs = experimentor.demonstration_sampler[sample_index]
    demo_labels = []
    for demo_index in demo_indexs:
        demo_labels.append(experimentor.get_label_space().index(experimentor.demonstration_set()[demo_index][1]))
    query_label = experimentor.get_label_space().index(experimentor.test_set()[sample_index][1])
    
    res = []
    for heads in ICL_attention[sample_index][layer]:
        temp = 0
        for i in range(len(demo_labels)):
            if demo_labels[i] == query_label:
                temp += heads[2 * i + 1]
        if temp == 0:
            res.append(0.0)
        else:
            res.append(temp.item())
    return res

def get_induction_magnitude_for_single_layer_and_single_sample(ICL_attention, experimentor, sample_index, layer):
    demo_indexs = experimentor.demonstration_sampler[sample_index]
    demo_labels = []
    for demo_index in demo_indexs:
        demo_labels.append(experimentor.get_label_space().index(experimentor.demonstration_set()[demo_index][1]))
    
    res = []
    for heads in ICL_attention[sample_index][layer]:
        temp = 0
        for i in range(len(demo_labels)):
            temp += heads[2 * i + 1]
        res.append(temp.item())
    return res

def get_induction_correctness(ICL_attention, experimentor):
    res = []
    for i in range(len(ICL_attention[0])):
        temp_layer = []
        for sample_index in range(len(ICL_attention)):
            attn_heads = get_induction_correctness_for_single_layer_and_single_sample(ICL_attention, experimentor, sample_index, i)
            temp_layer.append(torch.tensor(attn_heads).mean().item())
        avg_per_head = torch.tensor(temp_layer).mean(dim=0).tolist()
        res.append(avg_per_head)
    return res

def get_induction_magnitude(ICL_attention, experimentor):
    res = []
    for i in range(len(ICL_attention[0])):
        temp_layer = []
        for sample_index in range(len(ICL_attention)):
            attn_heads = get_induction_magnitude_for_single_layer_and_single_sample(ICL_attention, experimentor, sample_index, i)
            temp_layer.append(torch.tensor(attn_heads).mean().item())
        avg_per_head = torch.tensor(temp_layer).mean(dim=0).tolist()
        res.append(avg_per_head)
    return res