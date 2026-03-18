from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Ensure the base model is loaded in the correct dtype for merging
# We'll re-load the base model if `loaded_model` from previous step is still a PeftModel
# or if it's the quantized version.
# For merging, it's best to load the base model in full precision (or bfloat16 as used in compute_dtype)

print(f"Attempting to load base model: {model_name}")
base_model_for_merge = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16, # Use the compute dtype used during 4bit training for consistency
    device_map="auto"
)

# Load the PEFT adapter weights onto the base model
peft_model_path = "/kaggle/working/jenkins-tinyllama"
print(f"Loading PEFT adapter from: {peft_model_path}")
model_to_merge = PeftModel.from_pretrained(base_model_for_merge, peft_model_path)

# Merge LoRA layers into the base model
print("Merging LoRA layers into the base model...")
merged_model = model_to_merge.merge_and_unload()

# Define a new path for the merged model
merged_model_save_path = "/kaggle/working/jenkins-tinyllama-merged"

# Save the merged model and its tokenizer
print(f"Saving merged model to: {merged_model_save_path}")
merged_model.save_pretrained(merged_model_save_path)
loaded_tokenizer.save_pretrained(merged_model_save_path) # Use the already loaded tokenizer

print(f"✅ Merged model and tokenizer saved at {merged_model_save_path}")
