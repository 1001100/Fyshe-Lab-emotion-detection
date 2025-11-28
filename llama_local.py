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
        
        model.model.layers[i].register_forward_hook(get_activation(f"model.layers.{i}.down_proj")) # set hooks for each layer after down_proj
    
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
    
#Calling the model on the text inputs above and the categories in function
def call_model():
    '''
    runs the model with each input above, calling the text_input function to get inputs

    return: a list of dictionaries, each dictionary correspond to text input, and has 28 key value pairs of hidden representation tensors for each layer 

    '''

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

def main():
    set_hooks()

    lst_hidden_representations = call_model()

    percent_activations, number_of_activations = (na.percent_activations(lst_hidden_representations))
    l1_normalized = na.L1_normalization(percent_activations)
    entropy_per_layer = na.entropy(l1_normalized)
    
    print(number_of_activations)
    print(entropy_per_layer)

main()


   



















        


    

