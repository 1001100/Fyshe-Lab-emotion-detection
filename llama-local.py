from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

import torch.nn as nn
import torch
import json
import re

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
        

#Classify categories

categories = ['Postive', 'Neutral', 'Negative']

text_to_label = 'I really enjoyed the movie, it was fantastic!'

#Build prompt for classification 
 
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


print(hidden_representation["model.layers.0.down_proj"].shape) # --- Outputs torch.Size([1, 1, 3584])


"""
Model inputs input.shape of [1, 81] representing one sequence, and 81 different words transformed to tokens. When we extract tensor after down_proj,
it has shape of [1, 1, 3584] 

-- In the layer embed_tokens, it creates embeddings for each token and outputs a tensor of size [1, 1, 3584] Between this process,
it creates a vector of size 3584 for each token, so tensor size would be [1, 81, 3584]. - Quen model uses hidden size of 3584 -  

From what I found, it is pooling the expected tensor of [1, 81, 3584] down to [1, 1, 3584] within the embedding layer because we are 
running a classification query, so the [CLS] token can represent the sequence more efficiently. 
"""

def activated_neuron(dictionary):

    '''
    takes a dictionary of keys representing names of layers and values representing tensors corresponding to that layer

    for each tensor:
    - finds the highest value in the tensor, with the index of that highest value

    returns dictionary of keys representing names of layers, and values are list of [index, value] (index, value are stripped of tensor syntax)
    '''
    neuron_act = {}

    for key, value in dictionary.items():
        val = torch.max(dictionary[key])
        index = torch.argmax(dictionary[key])
        neuron_act[key] = [index.item(), val.item()]

    return neuron_act



#Are there more than one number of max values in each tensor per layer???

#find total number of neurons activated
#find max and min of neurons 

#create an average of activations among large sets of text, with positive and negative activations. 
#stanford sentiment treebank datasaet - find dataset with emotion classifiers 

#If time, find a count of neurons based on 

#Is the value of the of the neuron activation 




        


    

