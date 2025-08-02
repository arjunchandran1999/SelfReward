import re
import sys
from functools import partial
from random import randrange
from copy import deepcopy
from transformers import pipeline
import datasets
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass, field
from functools import wraps
from textwrap import dedent
from transformers import (Trainer, DataCollatorForLanguageModeling, TrainingArguments)
from trl import DPOTrainer
from beartype import beartype
from beartype.typing import Optional, Dict, List, Tuple, Union, Callable
from torchtyping import TensorType
from datasets import Dataset as ArrowDataset
import wandb
from trl import DPOTrainer
import transformers
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.nn import Module, ModuleList, Dropout
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import numpy as np
from numpy.lib.format import open_memmap
from bitsandbytes.nn.modules import Linear8bitLt, Linear4bit
from einops import rearrange, repeat
from accelerate import Accelerator
from tqdm import tqdm

# warning

if sys.maxsize <= (2 ** 32):
    print('you need to be on 64 bit system to use memmapped files of > 2GB')

# basic templating engine

import jinja2
jinja2_env = jinja2.Environment()

def find_variables_from_jinja_template(template: str):
    from jinja2 import meta
    ast = jinja2_env.parse(template)
    return meta.find_undeclared_variables(ast)

# helper

@contextmanager
def no_kaiming():
    old_iku = init.kaiming_uniform_
    init.kaiming_uniform_ = noop
    try: yield
    finally: init.kaiming_uniform_ = old_iku

_old_8init = Linear8bitLt.__init__
_old_4init = Linear4bit.__init__

def _new_4init(self, input_features, output_features, bias=True,
               device=None, **kwargs):
    with no_kaiming():
        return _old_4init(self, input_features, output_features, bias=bias,
                          device=device, **kwargs)



def _new_8init(self, input_features, output_features, bias=True, has_fp16_weights=True,
              memory_efficient_backward=False, threshold=0.0, index=None, device=None):
    with no_kaiming():
        return _old_8init(self, input_features, output_features, bias=bias, has_fp16_weights=has_fp16_weights,
                          memory_efficient_backward=memory_efficient_backward, threshold=threshold, index=index, device=device)

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def first(arr):
    return arr[0]

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

def identity(t, *args, **kwargs):
    return t

def prompt_mask_from_len(length, seq):
    seq_len, device = seq.shape[-1], seq.device
    return torch.arange(seq_len, device = device) < rearrange(length, '... -> ... 1')

def cast_tuple(t, length = 1, validate = False):
    out = t if isinstance(t, tuple) else ((t,) * length)
    assert not validate or len(out) == length
    return out

def cast_input(cast_fn):
    def decorator(fn):
        @wraps(fn)
        def inner(t, *args, **kwargs):
            t = cast_fn(t)
            return fn(t, *args, **kwargs)
        return inner

    return decorator

def cast_output(cast_fn):
    def decorator(fn):
        @wraps(fn)
        def output(*args, **kwargs):
            out = fn(*args, **kwargs)
            out = cast_fn(out)
            return out
        return output

    return decorator

# constants
# llm-as-judge prompt
# https://openreview.net/forum?id=uccHPGDlao

DEFAULT_LLM_AS_JUDGE_PROMPT = """
Review the user’s question and the corresponding response using the additive 5-point
scoring system described below. Points are accumulated based on the satisfaction of each
criterion:
- Add 1 point for relevancy.
- Add another point if the response is comprehensive.
- Award a third point if the response is useful.
- Grant a fourth point if the response is clearly written.
- Bestow a fifth point for a response that is high-quality, engaging, and insightful.
User: {{ prompt }}
Response: {{ response }}
After examining the user’s instruction and the response:
- Briefly justify your total score, up to 100 words.
- Conclude with the score using the format: “Score: <total points>”
"""



DEFAULT_REWARD_REGEX_TEMPLATE = """
Score: {{ reward }}
"""

def create_parse_reward_fn(reward_regex_template):
    assert find_variables_from_jinja_template(reward_regex_template) == {'reward'}, 'reward template must include "score" variable'
    reward_regex_str = jinja2_env.from_string(reward_regex_template).render(reward = "([0-9\.]+)")

    # @always(lambda: randrange(0, 10))
    def parse_reward_fn(llm_response: str) -> float:
        result = re.search(rf"{reward_regex_str}", llm_response)

        if not exists(result) or result.groups == 0:
            return None

        if not result.groups(1).isnumeric():
            return None

        return float(result.groups(1))

    return parse_reward_fn

# reward config

@dataclass
class RewardConfig:
    prompt_template: str
    reward_regex_template: Optional[str] = None
    parse_reward: Optional[Callable[[str], Optional[float]]] = None
    template_fn: Optional[Callable[..., str]] = None
    auto_dedent: bool = True

    def init(self):

        # maybe dedent

        if self.auto_dedent:
            self.prompt_template = dedent(self.prompt_template)

            if exists(self.reward_regex_template):
                self.reward_regex_template = dedent(self.reward_regex_template)

        # initialize render function for prompt and response template

        prompt_template = self.prompt_template
        assert find_variables_from_jinja_template(prompt_template) == {'prompt', 'response'}, 'template must include prompt and response templating variables'
        self.template_fn = jinja2_env.from_string(prompt_template).render

        # initialize the parse_reward if only the reward regex template is given

        if not exists(self.parse_reward):
            assert exists(self.reward_regex_template), 'reward_regex_template must be given if parse_reward is not passed in'
            self.parse_reward = create_parse_reward_fn(self.reward_regex_template)

        return self

# config, allowing for different types of reward prompting
# colocate with functions for extracting the response and reward

SELF_REWARD_PROMPT_CONFIG = dict(
    default = RewardConfig(
        prompt_template = DEFAULT_LLM_AS_JUDGE_PROMPT,
        reward_regex_template = DEFAULT_REWARD_REGEX_TEMPLATE
    ).init()
)

default_is_valid_reward_pair = lambda preferred_reward, unpreferred_reward: (preferred_reward != unpreferred_reward).all()

@beartype
def default_pick_paired_rewards_fn(rewards: Tensor):
    is_nan_mask = torch.isnan(rewards)
    rewards_max, rewards_min = rewards.clone(), rewards.clone()
    rewards_max[is_nan_mask] = -1e6
    rewards_min[is_nan_mask] = 1e6
    return torch.stack((rewards_max.argmax(dim = -1), rewards_min.argmin(dim = -1)))

# sft trainer

class SFTTrainer(Module):
    @beartype
    def __init__(
        self,
        model: Module,
        *,
        tokenizer: Callable,
        train_dataset: ArrowDataset,
        num_epochs: int = 3,
        start_learning_rate: float = 2e-4,
        dropout: float = 0.,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.model = model
        self.dropout = dropout
        self.tokenizer = tokenizer

        self.num_epochs = num_epochs
        self.ignore_index = ignore_index

        if isinstance(train_dataset, list):
            train_dataset = ConcatDataset(train_dataset)
        self.train_dataset = train_dataset
        self.start_learning_rate = start_learning_rate

    def forward(self):
        training_arguments = TrainingArguments(
            output_dir = './src_project/checkpoints/results',
            learning_rate=self.start_learning_rate,
            lr_scheduler_type="cosine",
            num_train_epochs=self.num_epochs,
            save_strategy="epoch",
            logging_dir="./src_project/logs",  # Directory for storing logs
            logging_steps=5,
            debug="underflow_overflow",
            report_to="wandb",
        )

        trainer = Trainer(self.model,
                          args=training_arguments,
                          data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False),
                          train_dataset=self.train_dataset
                          )

        trainer.train()
        self.model.save_pretrained('./src_project/checkpoints') # modify to pass in name

# reward generator class
class DPODataset(Dataset):
    def __init__(
        self,
        prompts: list,
        preferred: list,
        rejected: list
    ):
        self.prompts = prompts
        self.preferred = preferred
        self.rejected = rejected

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.preferred[idx], self.rejected[idx], self.prompts[idx]


class DPODatasetGenerator(Module):
    @beartype
    def __init__(
            self,
            model: Module,
            tokenizer,
            prompt_dataloader,
            num_preference_pairs,
            self_reward_model: Optional[Module] = None,
            num_candidate_responses: int = 2,
            *,
            reward_config: RewardConfig,
            consecutive_failure_limit=10
    ):
        super().__init__()

        self.model = model
        self.num_candidate_responses = num_candidate_responses
        self.consecutive_failure_limit = consecutive_failure_limit
        self.self_reward_model = default(self_reward_model, model)
        self.reward_config = reward_config
        self.tokenizer = tokenizer
        self.prompt_dataloader = prompt_dataloader
        self.num_preference_pairs = num_preference_pairs
        self.num_evals_to_average = 4

    @property
    def device(self):
        return self.accelerator.device

    def generate_reward(
            self,
            prompt: str,
            response: str,
            pipe,
    ) -> Optional[float]:

        """
        main contribution of the paper is the logic in this function
        in paper, they sample it 3 times and then average
        """

        device = next(self.model.parameters()).device
        template_fn = self.reward_config.template_fn
        parse_reward = self.reward_config.parse_reward

        reward_prompt_str = template_fn(prompt=prompt, response=response)

        reward_responses = []
        for i in range(self.num_evals_to_average):
            response = pipe(reward_prompt_str, return_full_text=False, do_sample=True, temperature=0.8, top_p=0.8, num_return_sequences=1, max_length=len(reward_prompt_str))
            reward_responses.append(response)

        rewards: List[Optional[float]] = [parse_reward(resp_str[0]['generated_text']) for resp_str in reward_responses]

        rewards = [*filter(exists, rewards)]  # for now, just filter out any failed responses

        if len(rewards) == 0:
            return None

        avg_reward = Tensor(rewards).mean().item()
        return avg_reward

    @torch.no_grad()
    def forward(self) -> DPODataset:
        failure_count = 0
        self.model
        device = next(self.model.parameters()).device
        num_generated = 0
        pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        pbar = tqdm(desc='generating dpo dataset with self-rewarding')
        prompts_lst = []
        preferred_lst = []
        rejected_lst = []
        prompt_dl = cycle(self.prompt_dataloader)
        while num_generated < self.num_preference_pairs:
            prompt: List[str] = next(prompt_dl).get('instruction')
            print(prompt)
            self.model.to(device)
            response1 = pipe(prompt, return_full_text=False, do_sample=True, temperature=0.8, top_p=0.8, num_return_sequences=1, truncation=True, max_length=len(prompt))[0]['generated_text']
            print("Response 1 \n", response1)
            reward1 = self.generate_reward(prompt, response1, pipe)
            response2 = pipe(prompt, return_full_text=False, do_sample=True, temperature=0.8, top_p=0.8, num_return_sequences=1, truncation=True, max_length=len(prompt))[0]['generated_text']
            print("Response 2 \n", response2)
            reward2 = self.generate_reward(prompt, response2, pipe)
            prompts_lst.append(prompt)
            if reward1 is None or reward2 is None:
                failure_count = failure_count + 1
                if failure_count > self.consecutive_failure_limit:
                    print("Model is incapable of self evaluation")
                    break
                continue
            failure_count = 0
            if reward1 > reward2:
                preferred_lst.append(response1)
                rejected_lst.append(response2)
            else:
                preferred_lst.append(response2)
                rejected_lst.append(response1)
            num_generated = num_generated + 1
            pbar.update(1)

        synthetic_dataset = datasets.Dataset.from_dict({"prompts": prompts_lst, "preferred": preferred_lst, "rejected": rejected_lst})

        return synthetic_dataset
# fine tuning configs

class FinetuneConfig:
    pass

default_dict = partial(field, default_factory = dict)

@dataclass
class SFTConfig(FinetuneConfig):
    train_dataset: ArrowDataset
    valid_dataset: Optional[Dataset] = None
    dropout: float = 0.1
    trainer_kwargs: dict = default_dict()

@dataclass
class SelfRewardDPOConfig(FinetuneConfig):
    prompt_dataset: Dataset
    num_generated_preference_pairs: int
    dpo_beta: float = 0.1
    max_seq_len: int = 1024
    rewarding_model: Optional[Module] = None   # defaults to self, but can be an external model, as done in OAIF https://arxiv.org/abs/2402.04792 (renamed "LLM Annotator")
    self_reward_config_keyname: str = 'default'
    is_valid_reward: Callable[[float], bool] = lambda reward: reward >= 0
    is_valid_reward_pair: Callable[[Tensor, Tensor], bool] = default_is_valid_reward_pair
    pick_paired_rewards_fn: Callable[[Tensor], Tensor] = default_pick_paired_rewards_fn
    dropout: float = 0.1
    early_stopper_eval_module: Optional[Module] = None
    num_train_steps: Optional[Module] = None
    num_candidate_responses: int = 4
    num_sampled_reward_responses: int = 3
    gen_temperature: float = 0.7
    gen_filter_kwargs: dict = default_dict()
    eval_temperature: float = 0.7
    eval_filter_kwargs: dict = default_dict()
    trainer_kwargs: dict = field(default_factory = dict)
    reward_generator_kwargs: dict = default_dict()

# generated default config for paper

@beartype
def create_default_paper_config(
    *,
    train_sft_dataset: ArrowDataset,
    self_reward_prompt_dataset: Union[Dataset, Tuple[Dataset, Dataset]],
    valid_sft_dataset: Optional[Dataset] = None,
    num_generated_preference_pairs = (3964, 6942),
    early_stopper_eval_module: Optional[Module] = None,
    dpo_num_train_steps: Optional[int] = None,
    sft_config: dict = dict(),
    self_reward_config: dict = dict()
) -> List[FinetuneConfig]:

    prompt_dataset_iter1, prompt_dataset_iter2 = cast_tuple(self_reward_prompt_dataset, 2, validate = True)
    num_generated_iter1, num_generated_iter2 = num_generated_preference_pairs

    return [
        SFTConfig(
            train_dataset = train_sft_dataset,
            valid_dataset = valid_sft_dataset,
            **sft_config
        ),
        SelfRewardDPOConfig(
            num_generated_preference_pairs = num_generated_iter1,
            prompt_dataset = prompt_dataset_iter1,
            num_train_steps = dpo_num_train_steps,
            early_stopper_eval_module = early_stopper_eval_module,
            **self_reward_config
        ),
        SelfRewardDPOConfig(
            num_generated_preference_pairs = num_generated_iter2,
            prompt_dataset = prompt_dataset_iter2,
            num_train_steps = dpo_num_train_steps,
            early_stopper_eval_module = early_stopper_eval_module,
            **self_reward_config
        )
    ]

# self-rewarding trainer class

class SelfRewardingTrainer(Module):
    @beartype
    def __init__(
        self,
        model_name,
        peft_config,
        bnb_config,
        *,
        finetune_configs: Union[Dict, List[FinetuneConfig]],
        tokenizer_encode: Callable[[str], TensorType['seq', int]],
        tokenizer_decode: Callable[[TensorType['seq', int]], str],
        tokenizer: Callable,
        self_reward_prompt_config: Union[RewardConfig, Dict[str, RewardConfig]] = SELF_REWARD_PROMPT_CONFIG,
        pad_id: int = -1,
        checkpoints_folder: str = './checkpoints',
        accelerate_kwargs: dict = dict()
    ):
        super().__init__()
        self.self_reward_prompt_config = self_reward_prompt_config
        if isinstance(self_reward_prompt_config, RewardConfig):
            self.self_reward_prompt_config = dict(default = self_reward_prompt_config)

        # finetune config

        if isinstance(finetune_configs, dict):
            finetune_configs = create_default_paper_config(**finetune_configs)

        # model and accelerator
        self.finetune_configs = finetune_configs
        self.accelerator = Accelerator(**accelerate_kwargs)
        self.peft_config = peft_config
        self.bnb_config = bnb_config
        self.model_name = model_name
        self.tokenizer = tokenizer
        # checkpoints folder

        checkpoints_folder = Path(checkpoints_folder)
        checkpoints_folder.mkdir(parents = True, exist_ok = True)
        self.checkpoints_folder = checkpoints_folder

    @property
    def unwrapped_model(self):
        return self.accelerator.unwrap_model(self.model)

    def print(self, *msg):
        self.accelerator.print(*msg)

    def wait(self):
        return self.accelerator.wait_for_everyone()

    def train(
        self,
        overwrite_checkpoints: bool = True
    ):

        for ind, config in enumerate(self.finetune_configs):
            finetune_stage = ind + 1

            if isinstance(config, SFTConfig):
                Linear8bitLt.__init__ = _new_8init
                Linear4bit.__init__ = _new_4init
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    device_map={"": 0},
                    trust_remote_code=True,
                    quantization_config=self.bnb_config
                )
                model_peft = get_peft_model(model, self.peft_config)
                del model
                trainer = SFTTrainer(
                    model_peft,
                    accelerator=self.accelerator,
                    dropout=config.dropout,
                    train_dataset=config.train_dataset,
                    valid_dataset=config.valid_dataset,
                    tokenizer=self.tokenizer,
                    **config.trainer_kwargs
                )

                self.trainers.append(('sft', trainer))

            elif isinstance(config, SelfRewardDPOConfig):
                assert exists(config.early_stopper_eval_module) ^ exists(
                    config.num_train_steps), 'either a validation module is passed in for early stopping, or a max number of training steps is specified'

                assert config.self_reward_config_keyname in self.self_reward_prompt_config, f'reward prompt must be one of {self.self_reward_prompt_config.keys()}'
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    device_map={"": 0},
                    trust_remote_code=True,
                    # quantization_config=self.bnb_config
                )
                self_reward_model = default(config.rewarding_model, model)

                self_reward_config = self.self_reward_prompt_config[config.self_reward_config_keyname]

                self_reward_dataset_generator = DPODatasetGenerator(
                    model=model,
                    self_reward_model=self_reward_model,
                    prompt_dataloader=config.prompt_dataset,
                    reward_config=self_reward_config,
                    num_preference_pairs=config.num_generated_preference_pairs,
                    tokenizer=self.tokenizer,
                    **config.reward_generator_kwargs
                )

                synthetic_data = self_reward_dataset_generator.forward()

                del model

                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    device_map={"": 0},
                    trust_remote_code=True,
                    quantization_config=self.bnb_config
                )
                model_peft = get_peft_model(model, self.lora_config)
                del model

                dpo_trainer = DPOTrainer(
                    model_peft,
                    train_dataset=synthetic_data,
                    tokenizer=self.tokenizer,
                    peft_config=self.peft_config,
                    beta=0.1,
                    max_prompt_length=1024,
                    max_length=1536,
                    num_train_epochs=3,
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=4,
                    gradient_checkpointing=True,
                    learning_rate=5e-5,
                    lr_scheduler_type="linear",
                    max_steps=200,
                    save_strategy="no",
                    logging_steps=1,
                    output_dir="src_project/checkpoint",
                    optim="paged_adamw_32bit",
                    warmup_steps=100,
                    fp16=True,
                    report_to="wandb",
                )

                dpo_trainer.train()

            else:
                raise ValueError(
                    f'you did not write out the logic for your custom trainer from your custom finetune config')


        self.print(f'self-reward training done')
