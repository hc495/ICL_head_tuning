from tqdm import tqdm as tqdm
import copy

class PID_control():
    def __init__(
            self, 
            init_correct_award,
            init_wrong_penalty,
            P_param, 
            I_param, 
            D_param,
            ):
        self.P = P_param
        self.I = I_param
        self.D = D_param
        self.correct_award = init_correct_award # we don't control this
        self.wrong_penalty = init_wrong_penalty
        self.last_error = 0
        self.integral = 0

    def get_control(self, error):
        self.integral += error
        control = self.P * error + self.I * self.integral + self.D * (error - self.last_error)
        self.last_error = error
        return control
    
    def update_step(self, error):
        control = self.get_control(error)
        self.wrong_penalty += control
        if self.wrong_penalty < 0:
            self.wrong_penalty = 0

    def __call__(
            self, 
            head_number_window
            ):
        if len(head_number_window) < 2:
            return self.correct_award, self.wrong_penalty
        error = head_number_window[-1] - head_number_window[-2]
        self.update_step(error)
        return self.correct_award, self.wrong_penalty
    

def generate_text_from_prefix_set(
        model, 
        tokenizer, 
        prefix_set, 
        max_length = 128,
    ):
    res = []
    for prefix in tqdm(prefix_set):
        tokenized = tokenizer(prefix, return_tensors="pt").to(model.device)
        generated = model.generate(
            **tokenized,
            max_length=max_length,
        )
        res.append(tokenizer.decode(generated.cpu()[0]))
    return res


def model_merge(
    model_list,
    alpha_list,
):
    ret_model = copy.deepcopy(model_list[0])
    state_dict = ret_model.state_dict()
    for key in state_dict.keys():
        state_dict[key] = sum([alpha * model.state_dict()[key] for model, alpha in zip(model_list, alpha_list)])
    ret_model.load_state_dict(state_dict)
    return ret_model


def task_vector(
    fine_tuned,
    original,
):
    state_dict1 = fine_tuned.state_dict()
    state_dict2 = original.state_dict()
    task_vector = {}
    for key in state_dict1.keys():
        task_vector[key] = state_dict1[key] - state_dict2[key]
    return task_vector


def add_task_vector_to_model(
    model,
    task_vector,
    alpha,
):
    state_dict = model.state_dict()
    for key in state_dict.keys():
        state_dict[key] += alpha * task_vector[key]
    model.load_state_dict(state_dict)
    return model