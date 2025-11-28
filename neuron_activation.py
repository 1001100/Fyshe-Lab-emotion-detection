import torch 
import torch.nn as nn
import numpy as np
import pandas as pd
import math

"""
Disregard layer distribution function
"""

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
      



def percent_activations(lst_dictionaries):
    '''
    --- Number of dictionaries in list == number of text inputs for the given emotion ---

    lst:dictioanries: list of dictionaries, each dictionary holds tensor values per layer

    takes each dictionary and finds the hgihest activated neuron for each layer across all dictionaries, then finds 
    the summation of all highest activatred neurons and calculates as a percentage of total dictionaries

    returns: 1. list of lists, containing 28 lists of 3584 activation percentages for each neuron across all text inputs (percent_activated)
             2. list of 28 values representing the total number of activated neurons per layer (number_of_activations)

    '''
    layer_names = list(lst_dictionaries[0].keys()) #Find names of layers, stored as keys in dict to loop through and find tensors
    num_inputs = len(lst_dictionaries) #Tracked later to find percentages based on number of dictionaries
    percent_activated = []

    number_of_activations = []
    
    #start by converting dictionaries and tensors to numpy arrays and floats, collecting by layer across all dictionaries
    for layer_name in layer_names:
        tensors = [] 
        
        #Ugly loop to convert dict of tensors to arrays and removing extra information 
        #IMPORTANT - Assuming tensors are of shape [1, 1, x] since classification pools tensor down
        for dictionary in lst_dictionaries:
            tensor = dictionary[layer_name]
            #convert BFloat16 to 
            arr = tensor.detach().cpu().float().numpy().squeeze().flatten()
            tensors.append(arr)

        #stack into (inputs x neurons) per layer
        activations_per_layer = np.stack(tensors, axis=0) #Stacks the same layers across dictionaries together, eg var = list(all layer(1)) 

        max_val = np.max(activations_per_layer, axis = 1) #Finds max values within each array, stores in order to loop through below

        bin_activations = []
        for i, x in enumerate(max_val): #Will replace all max values in corresponding arr with 1, else all 0, order from above retained
            indicated_max = np.where(activations_per_layer[i] == x, 1, 0)
            bin_activations.append(indicated_max) #add to new list

        pooled_activations = np.sum(bin_activations, axis=0) #Add all same-position neurons together, eg. shape(5, 100) --> shape(1, 100)

        sum_layer_activations = np.count_nonzero(pooled_activations) ;'''Finding the count of unique activated neurons OR should find the total count?'''
        number_of_activations.append(sum_layer_activations)

        percent_per_neuron = np.divide(pooled_activations, num_inputs) #Find the percentage each neuron is activated across dictionaries

        percent_activated.append(percent_per_neuron)

    
    return percent_activated, number_of_activations


def L1_normalization(percent_activated):
    '''
    percent_activated: List of 28 lists, each with 3548 values representing percentage of activation

    l1 normalize each layer

    return: list of 28 lists, each with 3548 normalized values
    '''
    l1_normalized = []
    for layer in percent_activated:
        sum = np.sum(layer) #Every value will be positive so not needed to find absolute value
        layer_norm = np.divide(layer, sum) #divide each value by the sum of all values in array
        l1_normalized.append(layer_norm) # add new normalized array

    return l1_normalized


def entropy(l1_normalized):
    '''
    l1_normalized: takes in list of 28 lists, each with 3548 normalized percentages 

    - finds the entropy of each list, or layer, and returns list of 28 entropy values

    return: list of 28 entropy values
    '''
    layer_entropy = []

    for layer in l1_normalized:
        log_layer = np.log(layer, where=layer != 0) #Replace each non zero value with its natural log, else zero 
        ent_per_layer = -np.sum(layer * log_layer) #Find the neg sum of (layer * log_layer)
        layer_entropy.append(ent_per_layer)

    return layer_entropy

        












    

