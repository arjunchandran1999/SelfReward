import sys
import gc
import pandas as pd
import torch
from huggingface_hub import login
from datasets import load_dataset
from datasets import Dataset as ArrowDataset
from torch.utils.data.dataset import Dataset
from peft import LoraConfig, get_peft_model

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers import GPTQConfig
from peft import prepare_model_for_kbit_training
from self_rewarding_lm_pytorch import (
    SelfRewardingTrainer,
    SFTConfig,
    SelfRewardDPOConfig,
    create_default_paper_config
)
import wandb
##Taken from rohanpaul_ai
from bitsandbytes.nn.modules import Linear8bitLt, Linear4bit
import torch.nn.init as init  # Importing the init module from PyTorch
from contextlib import contextmanager

#wandb.init(project="Self_Reward_Final_Project")

def noop (x=None, *args, **kwargs):
    "Do nothing"
    return x
###My code
def run_phi_models(model_id, sft_train_data, prompt_dataset):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    print(sft_train_data)
    def tokenize(sample):
        tokenized_text = tokenizer(sample["text"], padding="max_length", truncation=True, max_length=512)
        return tokenized_text

    tokenized_data = sft_train_data.map(tokenize, batched=True, desc="Tokenizing data", remove_columns=["instruction", "input", "output", "text"])
    print(tokenized_data)
    sft_train_dataset = TorchDataset(tokenized_data, check_len=True)
    print(sft_train_dataset)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    #model = AutoModelForCausalLM.from_pretrained(
    #    model_id,
    #    device_map={"": 0},
    #    trust_remote_code=True
        #quantization_config=bnb_config
    #)
    #print(model)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["k_proj", "q_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    #model_peft = get_peft_model(model, lora_config)
    #model_peft = model
    #model_peft.print_trainable_parameters()
    configs = create_default_paper_config(train_sft_dataset=tokenized_data,
                                                     self_reward_prompt_dataset=prompt_dataset, dpo_num_train_steps=2)
    configs.pop(0)
    trainer = SelfRewardingTrainer(
        model_id,
        lora_config,
        bnb_config,
        finetune_configs=configs,
        tokenizer_decode=tokenizer.decode,
        tokenizer_encode=tokenizer.encode,
        tokenizer=tokenizer
    )
    print("Beginning training")
    trainer.train()
class TorchDataset(Dataset):
    def __init__(self, data, check_len=False):
        if isinstance(data, ArrowDataset):
            self.dataset_list = [data]
        elif isinstance(data, list) and all(isinstance(d, ArrowDataset) for d in data):
            self.dataset_list = data
        else:
            raise ValueError("Input must be either a single datasets.arrow_dataset.Dataset or a list of such datasets.")

        # Calculate total length of the combined datasets
        self.total_length = sum(len(d) for d in self.dataset_list)
        if check_len:
            data_entry_len = self.assert_equal_length(self.dataset_list[0])
            for i in range(1, len(self.dataset_list)):
                assert data_entry_len == self.assert_equal_length(self.dataset_list[i])

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        # Find which dataset the idx belongs to
        for dataset in self.dataset_list:
            if idx < len(dataset):
                return dataset[idx]
            idx -= len(dataset)
        raise IndexError("Index out of range.")

    def assert_equal_length(self, dataset: ArrowDataset):
        lengths = set()
        for entry in dataset:
            lengths.add(len(entry['input_ids']))

        if len(lengths) > 1:
            raise AssertionError("Entries in the dataset have different lengths.")
        else:
            print("All entries in the dataset have the same length.")
            return lengths.pop()



if __name__ == '__main__':
    login(
      token="token_here",
      add_to_git_credential=True
    )
    alpaca_eval_prompts = None #Need to fix this for final evaluation
    data = load_dataset("tatsu-lab/alpaca", split="train")
    data_df = data.to_pandas()
    print(data_df.columns)
    prompt_dataset = ArrowDataset.from_pandas(pd.DataFrame(data_df["instruction"].copy(deep=True)))
    print(prompt_dataset)
    #Model list includes: , "roneneldan/TinyStories-1M", microsoft/phi-1 "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "meta-llama/Llama-2-7b-chat-hf"
    sft_dataset = ArrowDataset.from_pandas(data_df)
    model_ids = ["microsoft/phi-1"]
    run_phi_models(model_ids[0], sft_dataset, TorchDataset(prompt_dataset))
    torch.cuda.empty_cache()
    gc.collect()