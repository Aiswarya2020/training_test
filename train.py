# =============================
# 1. Install dependencies
# =============================
!pip install -q transformers datasets peft accelerate bitsandbytes trl

# =============================
# 2. Imports
# =============================
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

# =============================
# 3. Load TinyLlama
# =============================
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configure 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    quantization_config=bnb_config
)

# =============================
# 4. Create Dataset
# =============================
data = [
    {
        "text": """You are a DevOps expert.

Log:
ERROR: Dependency not found: numpy

Answer:
Main error: Missing numpy
Root cause: Package not installed
Fix: pip install numpy"""
    },
    {
        "text": """You are a DevOps expert.

Log:
ERROR: Port 8080 already in use

Answer:
Main error: Port conflict
Root cause: Another service using port
Fix: Kill process or change port"""
    },
    {
        "text": """You are a DevOps expert.

Log:
ERROR: Permission denied while accessing file

Answer:
Main error: Permission issue
Root cause: Insufficient privileges
Fix: Change file permissions"""
    },
    {
        "text": """You are a DevOps expert.

Log:
ERROR: ModuleNotFoundError: pandas

Answer:
Main error: Missing pandas
Root cause: Package not installed
Fix: pip install pandas"""
    },
    {
        "text": """You are a DevOps expert.

Log:
ERROR: Docker daemon not running

Answer:
Main error: Docker not running
Root cause: Docker service stopped
Fix: Start docker service"""
    }
]

dataset = Dataset.from_list(data)

# =============================
# 5. Tokenization
# =============================
def tokenize(example):
    tokenized_inputs = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )
    tokenized_inputs["labels"] = tokenized_inputs["input_ids"].copy() # Add labels for causal LM training
    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize)

# =============================
# 6. LoRA Configuration
# =============================
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# =============================
# 7. Training Arguments
# =============================
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=5,
    logging_steps=5,
    save_steps=20,
    learning_rate=2e-4,
    fp16=True,
    optim="paged_adamw_8bit"
)

# =============================
# 8. Trainer
# =============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# =============================
# 9. Train
# =============================
trainer.train()

# =============================
# 10. Save Model
# =============================
model.save_pretrained("/kaggle/working/jenkins-tinyllama")
tokenizer.save_pretrained("/kaggle/working/jenkins-tinyllama")

print("✅ Model saved at /kaggle/working/jenkins-tinyllama")
