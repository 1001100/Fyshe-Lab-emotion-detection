from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

import torch.nn as nn
import torch
import json
import re
import neuron_activation as na
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
import numpy as np
import pandas as pd



model_id = 'Qwen/Qwen2-7B-Instruct'
model = AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype='auto')
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code = True)


#Function extracts hidden representations from model

num_blocks = len(model.model.layers)

hidden_representation = {}

def get_activation(name):
    def hook(model, input, output):
        hidden_representation[name] = output.detach()        
    return hook




for i in range(num_blocks):
    
    model.model.layers[i].register_forward_hook(get_activation(f"model.layers.{i}.down_proj"))
        

'''
Classify categories
GoEmotions has strong dataset with 27 different emotions that could be categorized onto 5-8 emotions for purposes we need

https://research.google/blog/goemotions-a-dataset-for-fine-grained-emotion-classification/

'''
categories = ['Postive', 'Neutral', 'Negative']

text_to_label = 'I really enjoyed the movie, it was fantastic!'


prompt = f"""
You are a sentiment classifier. For the following text, respond with a JSON dictionary with each of the categories 
{categories} as keys and 0 or 1 as values indicating whether the sentiment applies.


Text: \"{text_to_label}\"
"""

#Chat template
messages = [
    {"role":"system", "content":"You are a helpful assistant."}, 
    {"role":"user", "content":prompt}
]
text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(text_input, return_tensors="pt").to(model.device)

outputs = model.generate(
    inputs.input_ids,
    max_new_tokens = 100,
    temperature = 1e-10,

    eos_token_id=tokenizer.eos_token_id, 
    #pad_token_id=tokenizer.eos_token_id,
)

#To better visualize what is being fed in the model

decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

match = re.search(r"\{.*\}", decoded, re.DOTALL)
if match: 
    labels = json.loads(match.group(0))
else: 
    print("error")


'''
When decoding the token inputs, it returns the same statement. This would give reason that it is procesisng the whole prompt and 
info, not just one word or letter

lst = inputs['input_ids']
original_message = tokenizer.decode(lst[0])

print(lst.shape) --- Outputs torch.Size([1, 81])'''


"""
Model inputs input.shape of [1, 81] representing one sequence, and 81 different words transformed to tokens. When we extract tensor after down_proj,
it has shape of [1, 1, 3584] 

-- In the layer embed_tokens, it creates embeddings for each token and outputs a tensor of size [1, 1, 3584] Between this process,
it creates a vector of size 3584 for each token, so tensor size would be [1, 81, 3584]. - Quen model uses hidden size of 3584 -  

From what I found, it is pooling the expected tensor of [1, 81, 3584] down to [1, 1, 3584] within the embedding layer because we are 
running a classification query, so the [CLS] token can represent the sequence more efficiently. 
"""


#Creating graph of bell curves of activations
# --- Useful to find the difference in neuron activations per layer per text input difference

mean, stdev = (na.layer_distribution(hidden_representation))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

x_min_1 = np.min(mean - 3*stdev)
x_max_1 = np.max(mean + 3*stdev)

x_1 = np.linspace(x_min_1, x_max_1, 500)

colors = plt.cm.viridis(np.linspace(0, 1, len(mean)))

for i, (m, s) in enumerate(zip(mean, stdev)):
    y = norm.pdf(x_1, loc=m, scale=s)
    ax1.plot(x_1, y, color=colors[i], label=f'Layer {i+1}')

ax1.set_xlabel("Neuron Activations")
ax1.set_ylabel("Probability")

ax1.set_title("Overlapping Curves for Probability of Nueron Activation by layer")
ax1.legend(fontsize=6)
ax1.grid(True)

plt.figtext(0.28, 0.83, "*Way to visualize standard deviation \n at each level", ha="center", fontsize = 10)

#Create graph with lines representing activations per layer 
#-- IN PROGRESS
# Need more text inputs and testing

percent_values = na.percent_activations([hidden_representation], 0.8)


layers = range(len(percent_values))


    
ax2.plot(layers, percent_values, marker="o", linewidth=1)

ax2.set_xlabel("Layers")
ax2.set_ylabel("% Activated per Layer")
ax2.set_title("Neuron Activation per Layer for Different Emotions")
ax2.set_xticks(layers)
ax2.set_xticklabels([f'{i+1}' for i in layers])
ax2.grid(True)

plt.show()





   



















        


    

