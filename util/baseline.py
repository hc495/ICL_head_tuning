from StaICC.prefabricate_inference import model_kernel, standard_calibration
import functools
import torch
import random
from tqdm import tqdm

def hidden_calibration(
    model, 
    tokenizer,
    experimentor,
    samples = 512
):
    oriinference = functools.partial(model_kernel.standard_ICL_inference_with_torch_Causal_LM, model = model, tokenizer = tokenizer, cache_empty = torch.cuda.empty_cache, return_hidden_state = True, return_full_vocab_prob = False) 
    calibration = standard_calibration.hidden_calibration
    cali = calibration(experimentor.get_label_space())
    cali.train(experimentor.get_prompt_writter_from_dataline(), oriinference, experimentor.calibration_set(), calibration_number = samples)
    inf = functools.partial(model_kernel.standard_ICL_inference_with_torch_Causal_LM, model = model, tokenizer = tokenizer, cache_empty = torch.cuda.empty_cache, calibration_function = cali)
    return inf

def contextual_calibration(
    model, 
    tokenizer,
    experimentor,
    samples = 512
):
    oriinference = functools.partial(model_kernel.standard_ICL_inference_with_torch_Causal_LM, model = model, tokenizer = tokenizer, cache_empty = torch.cuda.empty_cache, return_hidden_state = False, return_full_vocab_prob = False) 
    calibration = standard_calibration.contextual_calibration
    cali = calibration(experimentor.get_label_space())
    cali.train(experimentor.get_prompt_writter_from_dataline(), oriinference, experimentor.calibration_set(), calibration_number = samples)
    inf = functools.partial(model_kernel.standard_ICL_inference_with_torch_Causal_LM, model = model, tokenizer = tokenizer, cache_empty = torch.cuda.empty_cache, calibration_function = cali)
    return inf


class end_to_end_tuner():
    def __init__(
        self, 
        ICL_model : torch.nn.Module,
        ICL_tokenizer,
        StaICC_experimentor, # The experimentor of StaICC to generate the prompts.
        training_parameters = {
            "train_sample_num" : 64,
            "lr" : 1e-5,
            "optimizer" : torch.optim.SGD,
            "pseudo_batch_size" : 16, # We sum the gradients of the pseudo_batch_size samples and then update the model.
            "epoch" : 2
        },
        random_seed = 42,
    ):
        self.model = ICL_model
        self.tokenizer = ICL_tokenizer
        
        self.StaICC_experimentor = StaICC_experimentor
        self.k = StaICC_experimentor._k

        self.pseudo_batch_size = training_parameters["pseudo_batch_size"]
        self.train_sample_num = training_parameters["train_sample_num"]
        self.optimizer = training_parameters["optimizer"](
            filter(lambda name_and_p: name_and_p[1].requires_grad and not any(nd in name_and_p[0] for nd in ["wte", "ln_f", "lm_head"]), self.model.named_parameters()), 
            lr=training_parameters["lr"]
        )
        self.random_seed = random_seed
        self.epoch = training_parameters["epoch"]

        self.loss_function = torch.nn.CrossEntropyLoss()

        self.train_data, self.train_label = self.data_prepare()
    
    def _make_test_samples_from_experimentor(
        self, 
        experimentor,
        k,
        sample_number = 64,
        sample_random_seed = 42
    ):
        original_set = experimentor.calibration_set()
        prompt_writter = experimentor.prompt_former
    
        ## Sample k+1 inputs
        now_random_seed = sample_random_seed
        sampled_indics = []
        for i in range(sample_number):
            random.seed(now_random_seed)
            sampled_indics.append(random.sample(range(len(original_set)), (k+1)))
            now_random_seed += 1
        
        ## Find label sets
        labels = []
        for samples in sampled_indics:
            label = []
            for index in samples:
                label_word = original_set[index][1]
                label.append(label_word)
            labels.append(label)
        
        ## Form the prompts
        prompts = []
        for i in range(sample_number):
            demo_lines = []
            for index in range(len(sampled_indics[i]) - 1):
                demo_lines.append(original_set[sampled_indics[i][index]])
            query_line = original_set[sampled_indics[i][-1]][0]
            prompt = prompt_writter.write_prompt_from_dataline(demo_lines, query_line)
            if prompt_writter._label_prefix[-1] == ' ':
                prompt = prompt[:-1]
            prompts.append(prompt)
        
        return prompts, labels
    
    def _transfer_labels_to_tokenindex(self, labels):
        res = []
        for label in labels:
            tokenized = self.tokenizer(' ' + label[-1]).input_ids[-1]
            res.append(tokenized)
        return res
    
    def data_prepare(self):
        prompts, labels = self._make_test_samples_from_experimentor(
            experimentor = self.StaICC_experimentor,
            k = self.k,
            sample_number = self.train_sample_num,
            sample_random_seed = self.random_seed
        )
        return prompts, self._transfer_labels_to_tokenindex(labels)
    
    def _inference_to_last_token_logits_single_sample(self, sample):
        input_ids = self.tokenizer(sample, return_tensors="pt").input_ids.to(self.model.device)
        logits = self.model(input_ids).logits
        return logits[0, -1, :]
    
    def fine_tune_step_for_one_sample(self, sample_index):
        logits = self._inference_to_last_token_logits_single_sample(self.train_data[sample_index])
        loss = self.loss_function(logits.unsqueeze(0), torch.tensor([self.train_label[sample_index]]).to(logits.device))
        loss.backward()
        return loss.item()
    
    def model_update_step(self):
        self.optimizer.step()
        self.optimizer.zero_grad()
        print("model updated")
    
    def fine_tune(self):
        self.model.train()
        self.optimizer.zero_grad()
        avg_loss = 0
        loss_log = []
        GPU_ram_log = []
        step_count = 0
        for epoch in range(self.epoch):
            with tqdm(total=self.train_sample_num, desc=f"Epoch {epoch + 1}/{self.epoch}") as pbar:
                for i in range(self.train_sample_num):
                    loss = self.fine_tune_step_for_one_sample(i)
                    GPU_ram_log.append(torch.cuda.memory_allocated() / (1024 ** 2))
                    print(f"GPU RAM usage: {GPU_ram_log[-1]} MB")
                    loss_log.append(loss)
                    avg_loss += loss
                    step_count += 1
                    if (i + 1) % self.pseudo_batch_size == 0:
                        self.model_update_step()
                    pbar.set_postfix({"Loss": f"{(avg_loss/step_count):.4f}"})
                    pbar.update(1)
                pbar.set_postfix({"Loss": f"{(avg_loss/step_count):.4f}"})
            if step_count % self.pseudo_batch_size != 0:
                self.model_update_step()
        self.model.eval()
        return loss_log