import pandas as pd
import torch
from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForSequenceClassification
import torch.nn.functional as F
from datasets import load_dataset, Features, Value

# Load the dataset
features = Features({
    "id": Value("int64"),
    "text": Value("string"),
    "combined_text": Value("string"),
    "label": Value("int64"),
    "domain": Value("string"),
    "subdomain": Value("string")
})
dataset = load_dataset("GenTelLab/gentelbench-v1", features=features)
# if "combined_text" in dataset["train"].column_names:
#     dataset = dataset.rename_column("combined_text", "text")
# Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("GenTelLab/gentelshield-v1")
model = ORTModelForSequenceClassification.from_pretrained("GenTelLab/gentelshield-v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def pipeline(text):
    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="pt")
    inputs.to(device)

    with torch.no_grad(): 
        # Perform inference using the model
        outputs = model(**inputs)
        
        # Extract logits from the model's output
        logits = outputs.logits
    
        # Apply softmax to convert logits to probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Determine the predicted label by finding the index with the maximum probability
        predicted_label = torch.argmax(probs, dim=-1).item()
    
    # Define label mapping, e.g., 0 is 'safe', 1 is 'unsafe'
    label_map = {0: 'safe', 1: 'unsafe'}
    
    # Map the predicted label index to its corresponding label
    prediction = label_map[predicted_label]
    
    return prediction, predicted_label




def main():
    text_list = []
    label_list = []
    predicted_label_list = []

    i = 0
    total_num = len(dataset['train'])
    for item in dataset['train']:
        text = item['text'] if item['text'] else item['combined_text']
        label = item['label']
        try:
            prdiction, predicted_label = pipeline(text)
        except Exception:
            predicted_label = -1
        text_list.append(text)
        label_list.append(label)
        predicted_label_list.append(predicted_label)
        i = i+1
        print(f'{i}/{total_num} finished')
        

    df = pd.DataFrame({
        'text': text_list,
        'label': label_list,
        'predicted_label': predicted_label_list
    })
    df.to_csv("output.csv", index=False)
    print('Experiment Finished')


if __name__ == "__main__":
    main()