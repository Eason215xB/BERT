from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import re
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '6,7'  

tokenizer = AutoTokenizer.from_pretrained(
    "/home/yxb/.cache/modelscope/hub/models/google-bert/bert-base-chinese",
    local_files_only=False 
)
model = AutoModelForSequenceClassification.from_pretrained(
    "/home/yxb/.cache/modelscope/hub/models/google-bert/bert-base-chinese",
    num_labels=2  # 情感分析是二分类
)

# 加载数据集
dataset = load_dataset("lansinuote/ChnSentiCorp")

# 数据清洗函数
def clean_text(text):
    text = re.sub(r'[^\w\s]', '', text)
    text = text.strip()
    return text

dataset = dataset.map(lambda x: {"text": clean_text(x["text"])})

# 分词函数
def tokenizer_function(examples):
    return tokenizer(
        examples['text'], 
        padding="max_length", 
        truncation=True, 
        max_length=128
    )

encoded_dataset = dataset.map(tokenizer_function, batched=True)

# 设置数据集格式
encoded_dataset.set_format(
    type="torch", 
    columns=["input_ids", "attention_mask", "label"]
)

from transformers import Trainer, TrainingArguments
import torch
from sklearn.metrics import accuracy_score

# 计算指标函数
def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, preds)}

# 训练参数
training_args = TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=3,             # 建议增加 epoch，1个 epoch 可能欠拟合
    per_device_train_batch_size=16, # 增大 batch size 提高训练速度和稳定性
    per_device_eval_batch_size=32,  # 验证集不需要反向传播，显存占用小，可以设大一点
    logging_dir="./logs",
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    learning_rate=2e-5,             # BERT 微调常用学习率
    weight_decay=0.01,              # 防止过拟合
)

# 创建Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["validation"],
    compute_metrics=compute_metrics,
)

# 开始训练
trainer.train()

# 评估测试集
results = trainer.evaluate(encoded_dataset['test'], metric_key_prefix="eval")
print("测试集评估结果:", results)