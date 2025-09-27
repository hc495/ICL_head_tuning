import torch
import random
from tqdm import tqdm
import math
from . import functional

class head_tuner():
    def __init__(
        self, 
        ICL_model : torch.nn.Module,
        ICL_tokenizer,
        StaICC_experimentor, # The experimentor of StaICC to generate the prompts.
        correct_label_award : float = 1, # The award of the correct label.
        wrong_label_penalty : float = 1e-6, # The penalty of the wrong label.
        training_parameters = {
            "train_sample_num" : 64,
            "lr" : 1e-5,
            "optimizer" : torch.optim.SGD,
            "pseudo_batch_size" : 16, # We sum the gradients of the pseudo_batch_size samples and then update the model.
            "epoch" : 2
        },
        random_seed = 42,
        induction_head_judge = "inverse-proportion", # "inverse-proportion", "logarithm", "none"
        induction_head_attention_score_threshold : float = 0.5, # Parameter of the threshold of the attention score of the induction head. If the attention score is lower than this threshold, the head will not be fine-tuned.
        restricted_gradient = False, 
        attention_parameter_locating_function : callable = None, # Find the .parameter of the givne attention head and layer. Only used when restricted_gradient=True to locate which parameter to be updated. Since the location of the attention head is different in different models, this function should be implemented by the user.
        self_adaption_loss = "P", # "P", None, or "PID". If "P", the correct_label_award and wrong_label_penalty will be self-adapted. If "PID", the correct_label_award and wrong_label_penalty will be self-adapted by a PID controller.
        self_adaption_loss_decay = 0.02,
        PID_param_P = 0.015,
        PID_param_I = 0.001,
        PID_param_D = 0.001
    ):
        self.model = ICL_model
        self.tokenizer = ICL_tokenizer
        
        self.StaICC_experimentor = StaICC_experimentor
        self.k = StaICC_experimentor._k
        self.label_space_size = len(StaICC_experimentor.get_label_space())
        self.self_adaption_loss = self_adaption_loss
        self.self_adaption_loss_decay = self_adaption_loss_decay
        self.induction_head_attention_score_threshold = induction_head_attention_score_threshold
        self.induction_head_judge = induction_head_judge

        self.pseudo_batch_size = training_parameters["pseudo_batch_size"]
        self.train_sample_num = training_parameters["train_sample_num"]
        self.optimizer = training_parameters["optimizer"](
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=training_parameters["lr"]
        )
        self.random_seed = random_seed
        self.correct_label_award = correct_label_award
        self.wrong_label_penalty = wrong_label_penalty
        if self.correct_label_award < 0 or self.wrong_label_penalty < 0:
            raise ValueError("correct_label_award and wrong_label_penalty should be positive.")
        
        if self_adaption_loss == "P":
            normlization = self.correct_label_award + self.wrong_label_penalty
            self.wrong_label_penalty = math.pow(self.wrong_label_penalty, self.label_space_size - 1)
            self.correct_label_award = normlization - self.wrong_label_penalty
        elif self_adaption_loss == "PID":
            self.PID = functional.PID_control(
                init_correct_award = self.correct_label_award,
                init_wrong_penalty = self.wrong_label_penalty,
                P_param = PID_param_P,
                I_param = PID_param_I,
                D_param = PID_param_D
            )

        self.epoch = training_parameters["epoch"]
        self.restricted_gradient = restricted_gradient
        self.attention_head_locating_function = attention_parameter_locating_function
        if self.restricted_gradient and self.attention_head_locating_function is None:
            raise ValueError("If restricted_gradient is True, attention_head_locating_function should be provided.")

        self.train_data, self.true_and_false_labels, self.label_token_indexs = self.data_prepare()

        self.correct_label_award_log = []
        self.wrong_label_penalty_log = []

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
                label_index = original_set.find_index_from_label(label_word)
                label.append(label_index)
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

    def _transfer_label_indexs_to_true_and_false(self, labels):
        res = []
        for labelline in labels:
            line = []
            for i in range(len(labelline) - 1):
                if labelline[i] == labelline[-1]:
                    line.append(True)
                else:
                    line.append(False)
            res.append(line)
        return res

    def _batched_find_tokenized_label_word(self, tokenizer, experimentor, prompts):
        tokenized_label_words = []
        for prompt in prompts:
            tokenized_label_words.append(
                self.__find_tokenized_label_word(
                    tokenizer = tokenizer,
                    experimentor = experimentor,
                    prompt = prompt
                )
            )
        return tokenized_label_words

    def __find_tokenized_label_word(self, tokenizer, experimentor, prompt):
        tokenized_prompt_input_ids = tokenizer(prompt)['input_ids']
        fore_runner_loca = []
        label_words_loca = []
        divider = ' ' + experimentor.prompt_former._label_prefix
        if divider[-1] == ' ':
            divider = divider[:-1]

        tokenized_divider = tokenizer(divider)['input_ids']
        tokenized_divider = tokenized_divider[-2:]
        for i in range(len(tokenized_prompt_input_ids)):
            if tokenized_prompt_input_ids[i:i + len(tokenized_divider)] == tokenized_divider:
                fore_runner_loca.append(i + 1)
                label_words_loca.append(i + 2)
        return label_words_loca[:-1]
    
    def data_prepare(self):
        prompts, labels = self._make_test_samples_from_experimentor(
            experimentor = self.StaICC_experimentor,
            k = self.k,
            sample_number = self.train_sample_num,
            sample_random_seed = self.random_seed
        )
        true_and_false_labels = self._transfer_label_indexs_to_true_and_false(labels)
        label_token_indexs = self._batched_find_tokenized_label_word(
            tokenizer = self.tokenizer,
            experimentor = self.StaICC_experimentor,
            prompts = prompts
        )
        return prompts, true_and_false_labels, label_token_indexs

    def _inference_to_attention_scores_single_sample(
        self, 
        prompt
    ):
        tokenizered_prompt = self.tokenizer(prompt, return_tensors = "pt")['input_ids'].to(self.model.device)
        outputs = self.model(tokenizered_prompt, output_attentions=True)
        attentions = outputs.attentions
        return attentions
    
    def _is_induction_head(
        self,
        attention_scores,
        sample_index,
        layer,
        head
    ):
        attention_scores_head = attention_scores[layer][0][head][-1]
        sum_of_attention_scores_on_label = 0
        for label_index in self.label_token_indexs[sample_index]:
                sum_of_attention_scores_on_label += attention_scores_head[label_index].item()

        if self.induction_head_judge == "inverse-proportion":
            real_threshold = self.induction_head_attention_score_threshold / len(attention_scores_head)
            if sum_of_attention_scores_on_label < real_threshold:
                return False
            else:
                return True
        elif self.induction_head_judge == "logarithm":
            real_threshold = self.k / (self.k + math.log(len(attention_scores_head)))
            if sum_of_attention_scores_on_label < real_threshold:
                return False
            else:
                return True
        elif self.induction_head_judge == "none":
            return True
        else:
            raise ValueError("The induction_head_judge should be 'inverse-proportion' or 'logarithm'.")

    def loss_function_for_head(self, attention_scores, sample_index, layer, head):
        if not self._is_induction_head(attention_scores, sample_index, layer, head):
            return None # If the head is not an induction head, we will not fine-tune it. Use None to mark.
        loss = 0
        attention_scores_head = attention_scores[layer][0][head][-1]
        for label_index, label_correctness in zip(self.label_token_indexs[sample_index], self.true_and_false_labels[sample_index]):
            if label_correctness:
                loss += self.correct_label_award * (1 - attention_scores_head[label_index])
            else:
                loss += self.wrong_label_penalty * attention_scores_head[label_index]
        return loss
    
    def fine_tune_step_for_one_sample(self, sample_index):
        attention_scores = self._inference_to_attention_scores_single_sample(self.train_data[sample_index])
        affacted_heads_number = []
        total_loss = 0
        if not self.restricted_gradient:
            for layer in range(len(attention_scores)):
                affacted_heads_number_temp = 0
                for head in range(attention_scores[layer].size(1)):
                    loss = self.loss_function_for_head(attention_scores, sample_index, layer, head)
                    if loss is not None:
                        total_loss += loss
                        affacted_heads_number_temp += 1
                affacted_heads_number.append(affacted_heads_number_temp)
            if sum(affacted_heads_number) == 0 or total_loss == 0:
                return 0, affacted_heads_number
            total_loss.backward()
        else:
            for layer in range(len(attention_scores)):
                affacted_heads_number_temp = 0
                for head in range(attention_scores[layer].size(1)):
                    loss = self.loss_function_for_head(attention_scores, sample_index, layer, head)
                    if loss is not None:
                        affacted_heads_number_temp += 1
                        head_parameters = self.attention_head_locating_function(self.model, layer)
                        for parameters in head_parameters:
                            grad = torch.autograd.grad(loss, parameters, retain_graph=True)[0]
                            if parameters.grad is None:
                                parameters.grad = grad
                            else:
                                parameters.grad += grad
                        total_loss += loss
                affacted_heads_number.append(affacted_heads_number_temp)
            if sum(affacted_heads_number) == 0 or total_loss == 0:
                return 0, affacted_heads_number
        return total_loss.item(), affacted_heads_number
    
    def model_update_step(self, avg_head_number):
        if avg_head_number == 0:
            return

        self.optimizer.step()
        self.optimizer.zero_grad()
        print("model updated")
        self.batched_avg_heads.append(avg_head_number)

        # Rescale the correct_label_award and wrong_label_penalty
        if self.self_adaption_loss == "P" and len(self.batched_avg_heads) > 1:
            head_number_difference = self.batched_avg_heads[-1] - self.batched_avg_heads[-2]
            self.wrong_label_penalty *= 1.0 + self.self_adaption_loss_decay * head_number_difference
            self.correct_label_award *= 1.0 - self.self_adaption_loss_decay * head_number_difference
        elif self.self_adaption_loss == "PID":
            self.correct_label_award, self.wrong_label_penalty = self.PID(self.batched_avg_heads)
        print(f"wrong_label_penalty: {self.wrong_label_penalty}")
        print(f"correct_label_award: {self.correct_label_award}")
        self.correct_label_award_log.append(self.correct_label_award)
        self.wrong_label_penalty_log.append(self.wrong_label_penalty)
    
    def fine_tune(self):
        self.model.train()
        self.optimizer.zero_grad()
        avg_loss = 0
        avg_head_number = 0
        avg_heads = []
        self.batched_avg_heads = []
        loss_log = []
        GPU_ram_log = []
        step_count = 0
        head_number_in_batch_window = 0
        for epoch in range(self.epoch):
            with tqdm(total=self.train_sample_num, desc=f"Epoch {epoch + 1}/{self.epoch}") as pbar:
                for i in range(self.train_sample_num):
                    loss, affacted_heads_number = self.fine_tune_step_for_one_sample(i)
                    GPU_ram_log.append(torch.cuda.memory_allocated() / (1024 ** 2))
                    print(f"GPU RAM usage: {GPU_ram_log[-1]} MB")
                    loss_log.append(loss)
                    avg_heads.append(affacted_heads_number)
                    if sum(affacted_heads_number) == 0:
                        avg_loss += 0
                        avg_head_number += 0
                    else:
                        avg_loss += loss / sum(affacted_heads_number)
                        avg_head_number += sum(affacted_heads_number)
                        head_number_in_batch_window += sum(affacted_heads_number)
                    step_count += 1
                    if (i + 1) % self.pseudo_batch_size == 0:
                        self.model_update_step(head_number_in_batch_window / self.pseudo_batch_size)
                        head_number_in_batch_window = 0
                    pbar.set_postfix({"Loss": f"{(avg_loss/step_count):.4f}", "Affected Heads": f"{(head_number_in_batch_window/(step_count % self.pseudo_batch_size + 1)):.4f}"})
                    pbar.update(1)
                pbar.set_postfix({"Loss": f"{(avg_loss/step_count):.4f}", "Affected Heads": f"{(head_number_in_batch_window/(step_count % self.pseudo_batch_size + 1)):.4f}"})
            if step_count % self.pseudo_batch_size != 0:
                self.model_update_step(head_number_in_batch_window / (step_count % self.pseudo_batch_size + 1))
            head_number_in_batch_window = 0
        self.model.eval()
        return loss_log, avg_heads