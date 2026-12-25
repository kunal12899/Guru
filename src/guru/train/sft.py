"""SFT for one role adapter (answerer, citation_finder or verifier).

Not runnable yet: needs `pip install -e ".[train]"`, a GPU, a real base
model id and SFT data from stage 4. The shape of the job:

    base 8B model  --(LoRA, rank ~16)-->  one adapter per role
    data: data/processed/sft_<role>.jsonl in chat format
          {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}

Why one adapter per role instead of one fine-tune: each role is a narrow
skill with its own data, so it trains fast, can be retrained alone when its
eval drops, and at inference the adapters share one base model in memory.
"""
from __future__ import annotations


def train_role(role: str, base_model: str, data_path: str, out_dir: str,
               lora_r: int = 16, epochs: int = 2, lr: float = 2e-4) -> None:
    raise NotImplementedError("Training is stubbed; outline below.")
    # from datasets import load_dataset
    # from peft import LoraConfig
    # from trl import SFTConfig, SFTTrainer
    # ds = load_dataset("json", data_files=data_path, split="train")
    # peft_cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, target_modules="all-linear",
    #                       task_type="CAUSAL_LM")
    # cfg = SFTConfig(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
    #                 per_device_train_batch_size=4, gradient_accumulation_steps=4)
    # SFTTrainer(model=base_model, train_dataset=ds, args=cfg, peft_config=peft_cfg).train()
