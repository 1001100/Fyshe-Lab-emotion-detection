import torch 
import torch.nn as nn
import numpy as np
import pandas as pd


'''
Defining and calculating neuron activation a few different ways

1. Defining by standard deviation (k = 1, 2)
2. Calculating percentile based on multiple text inputs


benefit in finding the difference between all neurons across all layers for simple vs complex emotion text

Research concept activation vectors and usage


'''


def layer_distribution(dictionary):
    '''
    takes dictionary of layers, tensors
    takes stdev as number 

    returns the mean and stadnadrd deviations of each layer to plot diagrams
    '''

    means = []
    stdevs = []
    layer = 0
    for key, value in dictionary.items():
        mean = torch.mean(dictionary[key])
        stdev = torch.std(dictionary[key])
        means.append(mean.item())
        stdevs.append(stdev.item())
        layer += 1

    return np.array(means), np.array(stdevs)
      
'''
Recreating conditions in paper to find individual neuron activation and average of activations
'''
def percent_activations(lst_dictionaries, threshold):
    '''
    lst:dictioanries: list of dictionaries, each dictionary holds tensor values per layer
    threshold: the value you want to consider neurons as activated after pooling

    takes each dictionary and computes the percentage each neuron was activated (>0) across all text inputs

    returns: list of lists, containing 28 values of percentages for each layer of activation


    '''
    layer_names = list(lst_dictionaries[0].keys())
    num_inputs = len(lst_dictionaries)
    percent_activated = []

    #creates one list to store percentages to be indexed later
    

    #start by converting dictionaries and tensors to numpy arrays and floats, collecting by layer across all dictionaries
    for layer_name in layer_names:
        tensors = []
        layer_activated = []
        for dictionary in lst_dictionaries:
            tensor = dictionary[layer_name]
            #convert BFloat16 to 
            arr = tensor.detach().cpu().float().numpy().squeeze().flatten()
            tensors.append(arr)

        #stack into (inputs x neurons) per layer
        activations_per_layer = np.stack(tensors, axis=0)


        #calculate percentage exceed threshold for each input(or dictionary), per layer
        bin_activations = np.where(activations_per_layer > 0, 1, 0)
        pooled_activations = np.sum(bin_activations, axis=0)
        percent_per_neuron = np.divide(pooled_activations, num_inputs)

        threshold_activated = np.mean(percent_per_neuron >= threshold)
        percent_activated.append(threshold_activated)

    
    return percent_activated
        












    

