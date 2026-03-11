# Knowledge Distillation Notebook

This directory contains a complete knowledge distillation pipeline for training a smaller student model from the Seneca teacher model.

## Files

- **finetune.ipynb** - Main notebook with two-part distillation pipeline
- **chat_template.json** - Chat template configuration for formatting conversations
- **training_data.jsonl** - Training dataset with user queries only (no responses)
- **teacher_augmented_data.jsonl** - Generated dataset with queries + teacher responses (created in Part 1)

## Requirements

Install required packages:
```bash
pip install torch transformers datasets langchain-ollama accelerate bitsandbytes sentencepiece peft tqdm
```

## Prerequisites

1. **Ollama installed** with the Seneca model:
   ```bash
   ollama pull seneca
   ```

2. **GPU recommended** (but CPU training is supported)

## Usage

The notebook is divided into two distinct parts that can be run independently:

### Part 1: Generate Teacher-Augmented Dataset
1. Open `finetune.ipynb` in Jupyter or VS Code
2. Run cells in Part 1 sequentially (sections 1-5)
3. This will:
   - Load user queries from `training_data.jsonl`
   - Initialize teacher model (Seneca via Ollama)
   - Generate teacher responses for each query
   - Save augmented dataset to `teacher_augmented_data.jsonl`

### Part 2: Fine-tune Student Model
1. Continue in the same notebook or start fresh (Part 2 is independent)
2. Run cells in Part 2 sequentially (sections 1-7)
3. This will:
   - Load the augmented dataset (queries + teacher responses)
   - Load local student model (TinyLlama by default)
   - Fine-tune student model using the teacher's responses
   - Save the fine-tuned model
   - Test and compare outputs

**Note:** You can run Part 1 once and then experiment with different student models, training parameters, or chat templates in Part 2.

**Skip Part 1?** If you already have a query-response dataset, you can start directly from Part 2:
- Ensure your dataset is saved as `teacher_augmented_data.jsonl` 
- Format: `{"query": "User: Your question\n", "response": "The answer..."}`
- Jump straight to Part 2 in the notebook

## Customization

### Change Student Model
Edit the `STUDENT_MODEL_NAME` variable in cell 6:
```python
STUDENT_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# Alternatives: "microsoft/phi-2", "stabilityai/stablelm-2-zephyr-1_6b"
```

### Modify Training Data
Edit `training_data.jsonl` - each line should be a JSON object with USER QUERIES ONLY:
```json
{"messages": [{"role": "user", "content": "Your question here"}]}
```

The teacher model will generate responses for these queries. Any existing assistant responses in the file will be ignored.

### Adjust Chat Template
Edit `chat_template.json` to customize conversation formatting.

### Training Parameters
Modify training arguments in cell 9:
- `num_train_epochs`: Number of training epochs
- `per_device_train_batch_size`: Batch size per device
- `learning_rate`: Learning rate for optimizer

## Output

**Part 1:**
- **teacher_augmented_data.jsonl** - Dataset with queries + teacher responses

**Part 2:**
- **distilled_model/** - Checkpoints during training
- **distilled_student_model/** - Final trained model
- **logs/** - Training logs

## Notes

- **Two-part workflow**: Part 1 generates the dataset, Part 2 fine-tunes the model. They can be run independently.
- Training data should contain **only user queries** - teacher generates all responses
- First run will download the student model (~1-2GB)
- Training time depends on dataset size and hardware
- Teacher responses are generated once in Part 1 and saved
- GPU training is significantly faster than CPU
- You can reuse the augmented dataset from Part 1 for multiple fine-tuning experiments

## Troubleshooting

**Out of Memory**: Reduce batch size or use smaller student model
**Ollama connection error**: Ensure Ollama is running and Seneca model is installed
**Tokenization issues**: Check chat_template.json formatting
