## tokens

huggingface_token = "your_token_here"
ICL_k = 4
quantized = False
induction_head_attention_score_threshold = 20.0
correct_label_award = 1.0
wrong_label_penalty = 0.5
train_sample_num = 128
lr = 2e-5
pseudo_batch_size = 32
epoch = 2
random_seed = 42
no_fore_test = False
no_post_test = False
dont_save_model = False
generalization_test = False
restricted_gradient = False
induction_head_method = "logarithm"
self_adaption_loss = None
loss_adaption_factor = 0.015
PID_param_P = 0.03
PID_param_I = 0.005
PID_param_D = 0.005
lora_r = 16
MAUVE_test = False
MAUVE_test_prefix = "util/bookc_prefix.pickle"
test_type = "Normal"