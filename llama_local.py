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


# Function establishes hooks to extract hidden representations from model after down projection layer

hidden_representation = {} # much easier to keep as a global variable

def set_hooks():

    def get_activation(name):
        def hook(model, input, output):
            hidden_representation[name] = output.detach()       
        return hook

    num_blocks = len(model.model.layers)
    
    for i in range(num_blocks):
        
        model.model.layers[i].register_forward_hook(get_activation(f"model.layers.{i}.down_proj"))
    
    return hidden_representation


# Establishing text and prompt conditions

def text_input():

    text_input_pos = [
        'I really enjoyed the movie, it was fantastic!', 
        'That was an amazing restuarant, the food was great!'
    ]

    text_input_neg = [

    ]

    text_inputs = text_input_pos + text_input_neg
    
    return text_inputs
    

def call_model():

    lst_hidden_representations = []

    categories = ['Postive', 'Neutral', 'Negative']

    text_inputs = text_input()

    for sent in text_inputs:

        prompt = f"""
        Text: \"{sent}\"
        """

        system_message = f"You are a helpful sentiment classifier assistant. For the following text, respond with a JSON dictionary with each of the\
            categories {categories} as keys and 0 or 1 as values indicating whether the sentiment applies.."

        #Chat template
        messages = [
            {"role":"system", "content": system_message}, 
            {"role":"user", "content":prompt}
        ]
        text_input_token = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(text_input_token, return_tensors="pt").to(model.device)

        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens = 100,
            temperature = 1e-10,

            eos_token_id=tokenizer.eos_token_id, 
            #pad_token_id=tokenizer.eos_token_id,
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

        match = re.search(r"\{.*\}", decoded, re.DOTALL)

        

        if match: 
            try:
                labels = json.loads(match.group(0))
            except json.JSONDecodeError as e:
                print(f"JSON Error: {e}")
                print(f"Problematic string: {repr(match.group(0))}")
        else: 
            print("error")

        lst_hidden_representations.append(hidden_representation.copy())

    return lst_hidden_representations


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

def plot_prob_dens_curve_(ax, hidden_representation):
    mean, stdev = (na.layer_distribution(hidden_representation))

    x_min_1 = np.min(mean - 3*stdev)
    x_max_1 = np.max(mean + 3*stdev)

    x_1 = np.linspace(x_min_1, x_max_1, 500)

    colors = plt.cm.viridis(np.linspace(0, 1, len(mean)))

    for i, (m, s) in enumerate(zip(mean, stdev)):
        y = norm.pdf(x_1, loc=m, scale=s)
        ax.plot(x_1, y, color=colors[i], label=f'Layer {i+1}')

    ax.set_xlabel("Neuron Activations")
    ax.set_ylabel("Probability")

    ax.set_title("Overlapping Curves for Probability of Nueron Activation by layer")
    ax.legend(fontsize=6)
    ax.grid(True)

    plt.figtext(0.28, 0.83, "*Way to visualize standard deviation \n at each level", ha="center", fontsize = 10)

#Create graph with lines representing activations per layer 
#-- IN PROGRESS
# Need more text inputs and testing

def plot_activation_per_layer(ax, percent_values):

    layers = range(len(percent_values))

    ax.plot(layers, percent_values, marker="o", linewidth=1)

    ax.set_xlabel("Layers")
    ax.set_ylabel("% Activated per Layer")
    ax.set_title("Neuron Activation per Layer for Different Emotions")
    ax.set_xticks(layers)
    ax.set_xticklabels([f'{i+1}' for i in layers])
    ax.grid(True)

    plt.show()


set_hooks()

lst_hidden_representations = call_model()

percent_activations, number_of_activations = (na.percent_activations(lst_hidden_representations))
l1_normalized = na.L1_normalization(percent_activations)
print(number_of_activations)
entropy_per_layer = na.entropy(l1_normalized)

print(entropy_per_layer)


   



















        


    

