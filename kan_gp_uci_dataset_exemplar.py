# %%
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import site
import sys
import json
import shutil
from typing import Dict, Any, List, Tuple
from kan import *
import numpy as np
import torch
from torch.optim import Optimizer

import pdb
import pickle
import torch.nn.functional as F
from copy import deepcopy
from collections import deque, defaultdict
import math
from torch.utils.data import Dataset, ConcatDataset, Subset, random_split
# very simple case of multiplication (with bias, as forces results to be above zero)
# f = xy
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

from numba import jit
from itertools import chain

import re
import time
import random

# %%
class IdentityLayer(nn.Module):
    def __init__(self):
        super(IdentityLayer, self).__init__()
    
    def forward(self, x):
        return x

class SumLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.speed = False
        self.std = 0
        self.sum = 0
        
    def set_speed(self):
        self.speed = True
        return self
    
    def undo_speed(self):
        self.speed = False
        return self

    def forward(self, *inputs):
        # compute std and mean o f the inputs
        if not self.speed:
            self.std = torch.std(inputs[0], dim=0)[0].item()
            self.sum = torch.sum(inputs[0], dim=0)[0].item()
            return torch.sum(inputs[0], dim=1).unsqueeze(1) + self.bias 
        else:
            return torch.sum(inputs[0], dim=1).unsqueeze(1) + self.bias 
    
class LinearLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(LinearLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.speed = False
        self.reset_parameters()
        self.std = 0
        self.mean = 0

    def set_speed(self):
        self.speed = True
        return self
    
    def undo_speed(self):
        self.speed = False
        return self
        
    def reset_parameters(self):
        # fan_in = self.in_features
        # gain = nn.init.calculate_gain('leaky_relu', math.sqrt(5))
        # std = gain / math.sqrt(fan_in)
        # bound = math.sqrt(3.0) * std
        bound = 0.001 # ensure value is small
        nn.init.uniform_(self.weight, -bound, bound)
        
    def forward(self, x):
        # Apply sigmoid to the weights as gain
        # gain = torch.sigmoid(self.weight) # too nonlinear
        # linear_output = F.linear(x, gain)
        linear_output = F.linear(x, self.weight)
        
        # Compute the standard deviation of the output
        if not self.speed:
            self.std = torch.std(linear_output, dim=0)
            self.mean = torch.mean(linear_output, dim=0)
        
        return linear_output
        
    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}'


# %%
# test network on the whole dataset
def calculate_overall_accuracy(model, dataset_val, device='cpu'):
    correct = 0
    total = 0
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset_val, batch_size=min(len(dataset_val), 128), shuffle=False):
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    print(f'Overall Accuracy: {100 * correct / total:.2f}%')

# %%
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
# Load the digits dataset
digits = datasets.load_digits()
X = digits.data
y = digits.target
# scale X from 0 to 1 globally
X_scaled = X / 16.0
X_tensor = torch.FloatTensor(X_scaled)

# convert to Tensor of type long
y_tensor = torch.LongTensor(y)

# Group classes into tasks
task_classes = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
# task_classes = [(0), (1), (2), (3), (4), (5), (6), (7), (8), (9)]

# Create task datasets
tasks = []
for classes in task_classes:
    # Filter data by class
    task_mask = np.isin(y, classes)
    X_task = X_tensor[task_mask]
    y_task = y_tensor[task_mask]

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X_task, y_task, test_size=0.5, random_state=42)

    # Create PyTorch datasets
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    tasks.append((train_dataset, test_dataset))

datasets_train = []
datasets_val = []
for i, (train, test) in enumerate(tasks):
    datasets_train.append(train)
    datasets_val.append(test)
    print(f"Task {i}: Train size = {len(train)}, Test size = {len(test)}")

# merge all test_dataset
total_dataset_train = torch.utils.data.ConcatDataset(datasets_train)
total_dataset_val = torch.utils.data.ConcatDataset(datasets_val)


# %%
class DynamicDictNetwork(nn.Module):
    def __init__(self, num_outputs, gridno, mindomain, maxdomain, speed=True, device='cpu'):
        super(DynamicDictNetwork, self).__init__()
        self.layers = nn.ModuleDict()
        self.graph = {}
        self.layer_description = {}
        self.connected_to_outputs = {}
        self.num_outputs = num_outputs
        self.gridno = gridno
        self.layer_outputs = {}
        assert mindomain is not None, "mindomain is not provided"
        assert maxdomain is not None, "maxdomain is not provided"
        self.mindomain = mindomain
        self.maxdomain = maxdomain
        self.speed = speed
        self.device = device
        self.preceding_layer = {}

    def add_layer(self, name, layer):
        self.layers[name] = layer

    def update_description(self):
        self.layer_description = {}
        for input_layer, output_layers in self.graph.items():
            for layer in output_layers:
                layer_name = layer['layer_name']
                if layer_name not in self.layer_description:
                    self.layer_description[layer_name] = {}
                    self.layer_description[layer_name]['num_inputs'] = layer['num_inputs']
                    if 'vector_position' in layer:
                        self.layer_description[layer_name]['vector_position'] = layer['vector_position']
                    self.layer_description[layer_name]['layer_name'] = layer_name
                    if 'maxdomain' in layer:
                        self.layer_description[layer_name]['maxdomain'] = layer['maxdomain']

    def update_conn_outputs(self):
        self.connected_to_outputs = {}
        for input_layer, output_layers in self.graph.items():
            for layer in output_layers:
                if layer['layer_name'] == 'output':
                    self.connected_to_outputs[input_layer] = layer['vector_position']
    
    def update_graph(self, new_graph, reset=False, frozen_layers=None):

        if frozen_layers is None:
            frozen_layers = []
        self.graph = new_graph
        # Instantiate the layers
        for layer_name in self.graph.keys():
            for layer in self.graph[layer_name]:
                if (reset or layer['layer_name'] not in self.layers) and layer['layer_name'] not in frozen_layers:
                    if layer['layer_name'] == 'output':
                        self.add_layer(layer['layer_name'], IdentityLayer())
                    elif "sum" in layer['layer_name']:
                        self.add_layer(layer['layer_name'], SumLayer())
                        self.layers[layer['layer_name']] = self.layers[layer['layer_name']].set_speed()
                    elif layer['layer_name'] == 'input':
                        continue
                    elif 'linear' in layer['layer_name']:
                        self.add_layer(layer['layer_name'], LinearLayer(1, 1))
                        self.layers[layer['layer_name']] = self.layers[layer['layer_name']].set_speed()
                    elif 'identity' in layer['layer_name']:
                        self.add_layer(layer['layer_name'], IdentityLayer())
                    else:
                        # check if layer has maxdomain key
                        if 'maxdomain' in layer:
                            mymaxdomain = layer['maxdomain']
                        else:
                            mymaxdomain = self.maxdomain
                        # Check if layer['layer_name'] string contains a digit at the end
                        if re.search(r'\d$', layer['layer_name']):
                            self.add_layer(layer['layer_name'], KANSimp([1,1], grid=int(layer['layer_name'].split('_')[-1]), k=3, sp_trainable=False, sb_trainable=False, noise_scale=1e-3, grid_range=[self.mindomain, mymaxdomain], device=self.device, symbolic_enabled=False))
                            # scaler = torch.linspace(self.mindomain, self.maxdomain, steps=11).repeat(2, 1).T
                            # self.layers[layer['layer_name']].update_grid_from_samples(scaler.to(self.device))
                            if self.speed:
                                self.layers[layer['layer_name']] = self.layers[layer['layer_name']].speed()
                        else:
                            self.add_layer(layer['layer_name'], KANSimp([1,1], grid=self.gridno, k=3, sp_trainable=False, sb_trainable=False, noise_scale=1e-3, grid_range=[self.mindomain, self.maxdomain], device=self.device, symbolic_enabled=False))
                            # scaler = torch.linspace(self.mindomain, self.maxdomain, steps=11).repeat(2, 1).T
                            # self.layers[layer['layer_name']].update_grid_from_samples(scaler.to(self.device))
                            if self.speed:
                                self.layers[layer['layer_name']] = self.layers[layer['layer_name']].speed()

        # Instantiate sum_out* layers that have no incomings
        for layer_name in self.graph.keys():
            if layer_name not in self.layers and "sum_out" in layer_name:
                self.add_layer(layer_name, SumLayer())
        
        self.update_description()
        self.update_conn_outputs()
        self.sorted_layers = self.get_layer_order(self.graph)

    def get_layer_order(self,anngraph):
        num_unvisited_inputs = defaultdict(int)
        preceding_layers = defaultdict(list)

        # Initialize num_unvisited_inputs for all layers
        for layer in anngraph:
            num_unvisited_inputs.setdefault(layer, 0)
        
        # Build the graph
        for layer, connections in anngraph.items():
            for connection in connections:
                next_layer = connection['layer_name']
                num_unvisited_inputs[next_layer] += 1
                preceding_layers[layer].append(next_layer)

        # Start with all layers that have no incoming edges
        queue = deque([layer for layer in anngraph if num_unvisited_inputs[layer] == 0])
        layer_order = []

        while queue:
            current_layer = queue.popleft()
            layer_order.append(current_layer)
            for next_layer in preceding_layers.get(current_layer, []):
                num_unvisited_inputs[next_layer] -= 1
                if num_unvisited_inputs[next_layer] == 0:
                    queue.append(next_layer)

        return layer_order

    def get_layer_order_prev(self, anngraph, start_layer):
        num_unvisited_inputs = defaultdict(int)
        preceding_layers = defaultdict(list)
        for layer, connections in anngraph.items():
            for connection in connections:
                next_layer = connection['layer_name']
                num_unvisited_inputs[next_layer] += 1
                preceding_layers[layer].append(next_layer)
        queue = deque([start_layer])
        visited = set()
        layer_order = []
        while queue:
            current_layer = queue.popleft()
            if current_layer not in visited:
                visited.add(current_layer)
                layer_order.append(current_layer)
                if current_layer in preceding_layers:
                    for next_layer in preceding_layers[current_layer]:
                        num_unvisited_inputs[next_layer] -= 1
                        if num_unvisited_inputs[next_layer] == 0:
                            queue.append(next_layer)
        return layer_order

    def forward(self, x):
        output_raw = [None for _ in range(self.num_outputs)]
        layer_outputs = {'input': x}
        for layer_name in self.sorted_layers:
            if layer_name == 'input':
                continue
            inputs = []
            for input_layer, output_layers in self.graph.items():
                output_layers_names = [layer['layer_name'] for layer in output_layers]
                if layer_name in output_layers_names:
                    if input_layer == 'input':
                        inputs.append(layer_outputs[input_layer][:,self.layer_description[layer_name]['vector_position']].unsqueeze(1))
                    else:
                        inputs.append(layer_outputs[input_layer]) # TODO: appending is inefficient..
            if len(inputs) > 1:
                combined_input = torch.cat(inputs, dim=1)
            elif len(inputs) == 0:
               combined_input = torch.zeros(x.size(0), 1, device=x.device) 
            else:
                combined_input = inputs[0]
            if layer_name == 'output':
                continue
            else:
                layer_outputs[layer_name] = self.layers[layer_name](combined_input)
        for outlayers in self.connected_to_outputs.keys():
            output_raw[self.connected_to_outputs[outlayers]] = layer_outputs[outlayers]
        
        # Precompute batch size and device to avoid repeated attribute access.
        batch_size = x.size(0)
        device = x.device

        # Efficiently replace None values with a zero tensor using list comprehension.
        output_raw = [
            tensor if tensor is not None else torch.zeros(batch_size, 1, device=device)
            for tensor in output_raw
        ]

        self.output_tensor = torch.cat(output_raw, dim=1)
        output = self.layers['output'](self.output_tensor)
        # output = torch.softmax(output, dim=1)
        return output

    def forward_saved(self, x):
        output_raw = [None for _ in range(self.num_outputs)]
        self.layer_outputs = {'input': x}
        for layer_name in self.sorted_layers:
            if layer_name == 'input':
                continue
            inputs = []
            for input_layer, output_layers in self.graph.items():
                output_layers_names = [layer['layer_name'] for layer in output_layers]
                if layer_name in output_layers_names:
                    if input_layer == 'input':
                        inputs.append(self.layer_outputs[input_layer][:,self.layer_description[layer_name]['vector_position']].unsqueeze(1))
                    else:
                        inputs.append(self.layer_outputs[input_layer])
            if len(inputs) > 1:
                combined_input = torch.cat(inputs, dim=1)
            elif len(inputs) == 0:
               combined_input = torch.zeros(x.size(0), 1, device=x.device) 
            else:
                combined_input = inputs[0]
            if layer_name == 'output':
                continue
            else:
                self.layer_outputs[layer_name] = self.layers[layer_name](combined_input)
        for outlayers in self.connected_to_outputs.keys():
            output_raw[self.connected_to_outputs[outlayers]] = self.layer_outputs[outlayers]

        # Precompute batch size and device to avoid repeated attribute access.
        batch_size = x.size(0)
        device = x.device

        # Efficiently replace None values with a zero tensor using list comprehension.
        output_raw = [
            tensor if tensor is not None else torch.zeros(batch_size, 1, device=device)
            for tensor in output_raw
        ]

        self.output_tensor = torch.cat(output_raw, dim=1)
        output = self.layers['output'](self.output_tensor)
        # output = torch.softmax(output, dim=1)
        self.layer_outputs['outputsoft'] = output
        return output

    def delete_layers(self, layers_to_delete):
        # Delete layers from self.layers
        for layer_name in layers_to_delete:
            if layer_name in self.layers:
                del self.layers[layer_name]
        # Remove layers from self.graph
        # Remove keys that are layers to delete
        self.graph = {k: v for k, v in self.graph.items() if k not in layers_to_delete}
        # Remove connections to layers to delete
        for k in self.graph:
            self.graph[k] = [conn for conn in self.graph[k] if conn['layer_name'] not in layers_to_delete]
        # Update other attributes
        self.update_description()
        self.update_conn_outputs()
        # Remove from layer_description
        self.layer_description = {k: v for k, v in self.layer_description.items() if k not in layers_to_delete}
        # Remove from connected_to_outputs
        self.connected_to_outputs = {k: v for k, v in self.connected_to_outputs.items() if k not in layers_to_delete}
        # Remove from layer_outputs
        self.layer_outputs = {k: v for k, v in self.layer_outputs.items() if k not in layers_to_delete}
        # Rebuild sorted_layers
        self.sorted_layers = self.get_layer_order(self.graph)
def calculate_layer_output_difference(model, dataset_train, dataset_val, regcoeff, class_weights, ignore_indices=None):
    # get the outputs of each layer
    model_outputs = test_accuracy_saved(model, dataset_train, device='cpu')
# train model one epoch only
    # save original model
    torch.save(model.state_dict(), 'model_orig.pth')
    train_network(model, dataset_train, dataset_val, class_weights, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, single_epoch=True, device='cpu', graphnameslist = graphnameslist, freeze_prev_layers = False, target_accuracy=1.0, ignore_indices=ignore_indices) # set to ideal
    model_outputs_new = test_accuracy_saved(model, dataset_train, device='cpu')

# get the difference between the outputs of the two models
    diff = {}
    for layer in model_outputs.keys():
        diff[layer] = model_outputs[layer] - model_outputs_new[layer]

    sorted_diff = {k: v for k, v in sorted(diff.items(), key=lambda item: torch.sum(torch.abs(item[1])), reverse=True) if 'outputsoft' not in k}
    # return the first layer that has the highest difference and only contains the string hidden
    listed_diff = []
    for layer in sorted_diff.keys():
        if 'hidden' in layer and 'identity' not in layer:
            listed_diff.append(layer)
    
    # reload original model
    model.load_state_dict(torch.load('model_orig.pth'))
    return model, listed_diff



# %%
class MagnitudeScaledOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, alpha=1e-2):
        # params should be an iterable of parameters, e.g. model.parameters()
        defaults = dict(lr=lr, alpha=alpha)
        super(MagnitudeScaledOptimizer, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            alpha = group['alpha']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                
                # Compute scaling factor f(|theta|)
                scale = 1.0 / (1.0 + alpha * p.data.abs())
                # scale is a tensor matching p's shape, so this is element-wise

                # Apply the update
                p.data = p.data - lr * grad * scale

# %%

class AdamMagnitudeScaled(Optimizer):
    """
    Adam optimizer with an element-wise magnitude-based dampening factor.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        alpha=1e-2  # for magnitude scaling f(|theta|)
    ):
        """
        Args:
            params (iterable): Iterable of parameters to optimize.
            lr (float, optional): Base learning rate (Adam's alpha). Default: 1e-3.
            betas (Tuple[float, float], optional): Coefficients used for computing
                running averages of gradient and its square. Default: (0.9, 0.999).
            eps (float, optional): Term added to the denominator to improve
                numerical stability. Default: 1e-8.
            weight_decay (float, optional): Weight decay (L2 penalty). Default: 0.
            alpha (float, optional): Magnitude-scaling factor. Default: 1e-2.
        """
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if not 0.0 <= alpha:
            raise ValueError("Invalid alpha value: {}".format(alpha))

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            alpha=alpha,
        )
        super(AdamMagnitudeScaled, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            betas = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            alpha = group['alpha']

            # Unpack betas
            beta1, beta2 = betas

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data

                # Apply weight decay if needed
                if weight_decay != 0:
                    grad.add_(p.data, alpha=weight_decay)

                # Lazy state initialization
                state = self.state[p]

                if 'step' not in state:
                    state['step'] = 0
                    # Exponential moving averages of gradient and squared gradient
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']

                state['step'] += 1
                step_t = state['step']

                # Exponential moving average of gradient values
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Exponential moving average of squared gradient values
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction for first and second moments
                bias_correction1 = 1 - beta1**step_t
                bias_correction2 = 1 - beta2**step_t

                # Compute the Adam step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                adam_step = exp_avg / denom  # This is (hat{m}/sqrt{hat{v}})

                # Now apply magnitude-based scaling: f(|p|) = 1 / (1 + alpha * |p|)
                # This is done element-wise
                scale = 1.0 / (1.0 + alpha * p.data.abs())

                # Final parameter update
                p.data = p.data - step_size * adam_step * scale

        return loss
# %%

class AdamMagnitudeScaledLR(Optimizer):
    """
    Adam optimizer with an element-wise magnitude-based modification of the initial learning rate.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        alpha=1e-2,  # for magnitude scaling: effective lr = lr / (1 + alpha * |theta|)
        myregfactor = 1,
    ):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if not 0.0 <= alpha:
            raise ValueError("Invalid alpha value: {}".format(alpha))

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            alpha=alpha,
            myregfactor=myregfactor,
        )
        super(AdamMagnitudeScaledLR, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            base_lr = group['lr']
            betas = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            alpha = group['alpha']

            beta1, beta2 = betas

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data

                if weight_decay != 0:
                    grad.add_(p.data, alpha=weight_decay)

                state = self.state[p]
                if 'step' not in state:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1
                step_t = state['step']

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** step_t
                bias_correction2 = 1 - beta2 ** step_t

                # Compute denominator as in Adam
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                # Compute the Adam step (m_hat / sqrt(v_hat))
                adam_step = exp_avg / denom

                # Compute the effective learning rate element-wise:
                # effective_lr = base_lr / (1 + alpha * |p|)
                effective_lr = base_lr / (1.0 + alpha * p.data.abs())
                # Compute the step size using the effective learning rate
                step_size = effective_lr * math.sqrt(bias_correction2) / bias_correction1

                # Final parameter update using the modified (element-wise) step size
                p.data = p.data - step_size * adam_step

        return loss


# %%

def load_regfactorlist(filename="taskxregfactorlist.txt"):
    """
    Loads a list of regularization factors from a file.
    
    Args:
        filename (str): Path to the file containing regularization factors.
                       Default is "regfactorlist.txt".
    
    Returns:
        list: A list of integers representing regularization factors.
             Returns an empty list if the file doesn't exist or can't be read.
    """
    try:
        with open(filename, 'r') as f:
            # Read all lines, strip whitespace, convert to integers
            regfactorlist = [int(line.strip()) for line in f if line.strip()]
        return regfactorlist
    except FileNotFoundError:
        print(f"Warning: {filename} not found. Returning empty list.")
        return []
    except Exception as e:
        print(f"Error loading regfactorlist: {e}")
        return []

# %%

def train_network(model, dataset_train, dataset_val, class_weights, num_epochs=200, learning_rate=1e-3, lamb=0., lamb_l1=1., lamb_entropy=2., lamb_coef=0., lamb_coefdiff=0., regcoeff=1.0, stop_lr=1e-6, single_epoch=False, device='cpu', graphnameslist = None, fix_epochs = False, freeze_prev_layers = True, patience_accuracy = None, target_accuracy = 1.0, ignore_indices=None):
    def reg(acts_scale, layername):
        reg_ = 0.
        for i in range(len(acts_scale)):
            vec = acts_scale[i]  # .reshape(-1, )
            
            l1 = torch.sum(vec)
            p_row = vec / (torch.sum(vec, dim=1, keepdim=True) + 1)
            p_col = vec / (torch.sum(vec, dim=0, keepdim=True) + 1)
            entropy_row = - torch.mean(torch.sum(p_row * torch.log2(p_row + 1e-4), dim=1))
            entropy_col = - torch.mean(torch.sum(p_col * torch.log2(p_col + 1e-4), dim=0))
            reg_ += lamb_l1 * l1 + lamb_entropy * (entropy_row + entropy_col)  # both l1 and entropy

        # regularize coefficient to encourage spline to be zero
        for i in range(len(getattr(model.layers, layername).act_fun)):
            coeff_l1 = torch.sum(torch.mean(torch.abs(getattr(model.layers, layername).act_fun[i].coef), dim=1))
            coeff_diff_l1 = torch.sum(torch.mean(torch.abs(torch.diff(getattr(model.layers, layername).act_fun[i].coef)), dim=1))
            reg_ += lamb_coef * coeff_l1 + lamb_coefdiff * coeff_diff_l1

        return reg_

    global regfactor
    global itergrad 

    nograd = False # make learning continuous

    rng = np.random.default_rng()
    linearcoeff = 1e-2
    gain = 1
    # Move model to the device (e.g., GPU if available)
    model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
    # define param_group using the list of layer names on graphnameslist, where each element contains a list of layers with a corresponding learning rate
    regfactorlist = load_regfactorlist()

    param_group = []
    valid_layers = []
    
    if len(graphnameslist) == 0:
        pass
    else:
        # First identify all valid layers and build a mapping
        for i in range(len(graphnameslist)):
            for j, layer in enumerate(graphnameslist[i]):
                if layer in model.layers:
                    valid_layers.append((i, j, layer))
        
        # defining the values for necessary properties of the optimizer
        if freeze_prev_layers or nograd:
            for i, j, layer in valid_layers:
                param_group.append({'params': model.layers[layer].parameters(), 'lr': learning_rate, 'alpha': 1})
                for param in model.layers[layer].parameters():
                    param.requires_grad = False
        else:
            for i, j, layer in valid_layers:
                param_group.append({'params': model.layers[layer].parameters(), 'lr': learning_rate, 'alpha': 1})
                for param in model.layers[layer].parameters():
                    param.requires_grad = True

    # Safely apply the regfactorlist to valid parameters
    for idx, (i, j, layer) in enumerate(valid_layers):
        if idx < len(regfactorlist):
            param_group[idx]['myregfactor'] = regfactorlist[idx]
            param_group[idx]['alpha'] = gain * regfactorlist[idx]
        else:
            # Default values for any extra layers beyond regfactorlist length
            param_group[idx]['myregfactor'] = 1
            param_group[idx]['alpha'] = gain * 1

    # add to the param_group layers that are not in the graphnameslist
    all_id_layers = [layer for _, _, layer in valid_layers]
    for layer in model.layers.keys():
        if layer not in all_id_layers:
            # print(f"Layer {layer} is trainable.")
            param_group.append({'params':model.layers[layer].parameters(), 'lr':learning_rate, 'alpha':1e-3})
            # These are newly added layers, so we add default myregfactor
            param_group[-1]['myregfactor'] = 1

    # optimizer = MagnitudeScaledOptimizer(param_group, lr=learning_rate, alpha=1e-3)
    optimizer = AdamMagnitudeScaledLR(param_group)
    # optimizer = optim.Adam(param_group, lr=learning_rate)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3*(lengraphnameslist+1))
    scheduler = CustomReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)
    ds_train = ConcatDataset(list(dataset_train.values()))

    dataloader = DataLoader(ds_train, batch_size=50, shuffle=True)

    if single_epoch:
        num_epochs = 1

    patience_ct = 0
    best_inaccuracy = 1
    for epoch in range(num_epochs):
        for batch in dataloader:
            inputs, targets = batch

            # Move inputs and targets to the device
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Forward pass
            outputs = model(inputs)
            
            # Calculate loss with ignore_indices handling
            if ignore_indices:
                # Zero out the outputs for ignored indices to prevent training on these classes
                for idx in ignore_indices:
                    # outputs[:, idx] = -float('inf')
                    outputs[:, idx] = -1
            
            loss = criterion(outputs, targets)

            # iterate over all layers and compute the regularization term
            reg_ = 0
            if lamb != 0.:
                for layername in model.layers:
                    # TODO: for parallelization
                    # if sumlayer, then no regularization
                    if 'sum' in layername or 'output' in layername or 'input' in layername or 'identity' in layername:
                        continue
                    elif 'linear' in layername:
                        # regularize the weight, where the layer is a Linear layer multiplied by its 
                        reg_ += model.layers[layername].weight.norm(1) * linearcoeff
                    else:
                        model.layers[layername].attribute()
                        reg_ += reg(getattr(model.layers, layername).edge_actscale, layername)

                    loss = loss + lamb * reg_ * regcoeff
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # print the bias of sum_out layers
        # regfactor += rng.integers(low=1, high=(lengraphnameslist+2))
        if not nograd:
            regfactor += 1 # for sum bias regularization for now
        # Test accuracy on validation set, using dataset_val
        correct = 0
        total = 0
        total_loss = 0
        loss_ct = 0
        model.eval()

        ds_val = ConcatDataset(list(dataset_val.values()))

        with torch.no_grad():
            for batch in DataLoader(ds_val, batch_size=100, shuffle=False):
                inputs, targets = batch

                # Move inputs and targets to the device
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                        
                loss = criterion(outputs, targets)
                total_loss += loss.item()
                loss_ct += 1

                # Move outputs back to CPU to calculate accuracy
                _, predicted = torch.max(outputs.data.cpu(), 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        # Adjust learning rate based on validation accuracy
        # scheduler.step(1 - correct / total)
        
        # Adjust learning rate based on validation loss
        scheduler.step(total_loss / loss_ct, gain = gain, incr = len(ds_train))
        current_lr = scheduler.get_last_lr()[-1]
        
        # Test accuracy on full validation set (optional, you may call another function here)
        # calculate_overall_accuracy(model, dataset_val, device='cuda')
        print(f'Epoch Accuracy: {100 * correct / total:.2f}% with Loss: {total_loss / loss_ct:.8f} on epoch {epoch}')
        # if force_stop_val is not None:
        #     if (1 - correct / total) < force_stop_val:
        #         print(f"Stopping training as target accuracy is reached.")
        #         return 1 - correct / total
        inaccuracyx = 1 - correct / total
        # if target_accuracy is not None:
        #     if patience_accuracy is not None:
        #         # patience_accuracy is the extra number of epochs once the target accuracy is reached
        #         if correct / total > target_accuracy:
        #             patience_ct += 1
        #             if patience_ct > patience_accuracy:
        #                 print(f"Stopping training as target accuracy is reached and patience is reached.")
        #                 return inaccuracyx
        #     else:
        #         if correct / total > target_accuracy:
        #             print(f"Stopping training as target accuracy is reached.")
        #             return inaccuracyx

        if fix_epochs:
            continue

        if correct / total >= target_accuracy:
            print(f"Target accuracy is met. Stopping training.")
            print(f'Accuracy: {100 * correct / total:.2f}% with Loss: {total_loss / loss_ct:.8f}')
            break

        elif current_lr < stop_lr:
            # Print current learning rate and accuracy
            print(f'Accuracy: {100 * correct / total:.2f}% with Loss: {total_loss / loss_ct:.8f}')
            print(f"Learning rate is now {current_lr}. Stopping training due to low learning rate.")
            break

    with open("taskxregfactorlist.txt", "w") as f:
        myct = 0
        for i in range(len(graphnameslist)):
            for layer in graphnameslist[i]:
                if layer in model.layers:
                    # print(f"Layer {layer} is trainable.")
                    if myct < len(param_group):
                        f.write(f"{param_group[myct]['myregfactor']}\n")
                    else:
                        f.write(f"{1}\n")

                myct += 1   

    return inaccuracyx


# %%
# test accuracy on validation set, using dataset dataset_val
def test_accuracy_saved(model, dataset_val, device='cpu', batch_size=128):
    model = get_attributes(model)
    correct = 0
    total = 0
    with torch.no_grad():
        model_outputs = {}

        ds = ConcatDataset(list(dataset_val.values()))
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model.forward_saved(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            # accumulate the outputs of each layer
            # check if model_outputs is empty
            if not model_outputs:
                for layer in model.layer_outputs.keys():
                    model_outputs[layer] = torch.sum(torch.abs(model.layer_outputs[layer]), dim=0)
                    # aggregate the outputs of each layer, which is a tensor
            else:
                # add the outputs of each layer
                for layer in model.layer_outputs.keys():
                    model_outputs[layer] += torch.sum(torch.abs(model.layer_outputs[layer]), dim=0)
   
    return model_outputs

def test_inaccuracy(model, dataset_val, device='cpu', batch_size=128):
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    loss_ct = 0
    ds_val = ConcatDataset(list(dataset_val.values()))
    with torch.no_grad():
        for batch in DataLoader(ds_val, batch_size=100, shuffle=False):
            inputs, targets = batch

            # Move inputs and targets to the device
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Move outputs back to CPU to calculate accuracy
            _, predicted = torch.max(outputs.data.cpu(), 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

    return 1 - correct / total


# %%
class DuplicateNode():
    def __init__(self, anngraph, default_grid=5):
        self.hidden_ct = 0
        self.sum_ct = 1
        self.anngraph = anngraph # linked
        self.update_preceding_layer(self.anngraph)
        self.update_description(self.anngraph)
        self.default_grid = default_grid
        self.num_new_layers = 0

    def update_preceding_layer(self, anngraph):
        self.preceding_layer = {}
        for key in anngraph.keys():
            for i in range(len(anngraph[key])):
                if anngraph[key][i]['layer_name'] not in self.preceding_layer:
                    self.preceding_layer[anngraph[key][i]['layer_name']] = [key]
                else:
                    self.preceding_layer[anngraph[key][i]['layer_name']].append(key) # does not happen?

    def update_description(self, anngraph):
        self.layer_description = {}
        # First, add all keys as potential layer names if desired
        for key in anngraph.keys():
            if key not in self.layer_description:
                # You might define a default value for num_inputs if needed, e.g. 0
                self.layer_description[key] = {'num_inputs': 0, 'layer_name': key}
        # Then update based on connection entries
        for input_layer, output_layers in anngraph.items():
            for layer in output_layers:
                layer_name = layer['layer_name']
                if layer_name not in self.layer_description:
                    self.layer_description[layer_name] = {}
                    self.layer_description[layer_name]['num_inputs'] = layer['num_inputs']
                    if 'vector_position' in layer:
                        self.layer_description[layer_name]['vector_position'] = layer['vector_position']
                    self.layer_description[layer_name]['layer_name'] = layer_name


    def get_connected_layer(self, anngraph, layer):
        for key in anngraph.keys():
            if key == layer:
                for i in range(len(anngraph[key])):
                    if "sum_out" in anngraph[key][i]['layer_name']:
                        return self.preceding_layer[layer][0]
                return anngraph[layer][0]['layer_name']

    def get_in_out_layers(self, anngraph, layer):
        input_layers = []
        output_layers = []
        for key in anngraph.keys():
            if key == layer:
                for i in range(len(anngraph[key])):
                    output_layers.append(anngraph[key][i]['layer_name'])
            for i in range(len(anngraph[key])):
                if anngraph[key][i]['layer_name'] == layer:
                    input_layers.append(key)
        return input_layers, output_layers
    
    def duplicate_set(self, anngraph, layername):
        self.update_preceding_layer(anngraph)
        self.update_description(anngraph)
        nodename = self.get_connected_layer(anngraph, layername)
        inputs, outputs = self.get_in_out_layers(anngraph, nodename)
        newlayers = []
        # edge_list_in = ['5', '10', '20', '50']
        edge_list_in =['linear','5','10','20','50']
        for i in range(len(inputs)):
            if "hidden" in inputs[i] and not "grid" in inputs[i] and not "inx" in inputs[i]: # preceding layer is default input # TODO: the first two cases need to be managed correctly.
                # for edge in [edge_list_in[i]]:
                for edge in edge_list_in:
                    mylayer = "hidden_inx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})

            elif "hidden" in inputs[i] and "inx" in inputs[i]: # preceding layer is cloned input
                # extract type
                # for edge in [edge_list_in[i]]:
                for edge in edge_list_in:
                    mylayer = "hidden_inx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            
            elif "hidden" in inputs[i] and "grid" in inputs[i]:
                # for edge in [edge_list_in[i]]:
                for edge in edge_list_in:
                    mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            elif "linear" in inputs[i]:
                mylayer = "linear_hidden_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            elif "identity" in inputs[i]:
                mylayer = "identity_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})

            self.hidden_ct += 1

        # connect the new layers to the sum layer
        sumlayer = "sum_{}".format(self.sum_ct)
        for i in range(len(newlayers)):
            anngraph[newlayers[i]] = [{'layer_name':sumlayer, 'num_inputs':len(newlayers)}]
        # connect the sum layer to new layers

        anngraph[sumlayer] = []
        newlayers = []

        # for edge in ["linear", *[str(np.random.randint(5, 51)) for _ in range(1)]]:
        # for edge in ["linear", '5', '10', '20', '50']:
        for edge in ['linear','5','10','20','50']:
            if edge == 'linear':
                mylayer = "linear_hidden_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                continue
            elif edge == 'identity':
                mylayer = "identity_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                continue
            mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
            newlayers.append(mylayer)
            anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})

        self.sum_ct += 1

        for i in range(len(newlayers)):
            anngraph[newlayers[i]] = [{'layer_name':'sum_{}'.format(self.sum_ct), 'num_inputs':2, 'deletable':True}]

        #connect the sum layer to outputs
        # edge_list_out = [str(np.random.randint(5, 51)) for _ in range(len(outputs))]
        edge_list_out = ['linear','5','10','20','50']
        self.hidden_ct += 1
        newlayers = []
        anngraph['sum_{}'.format(self.sum_ct)] = []
        for i in range(len(outputs)):            
            if "hidden" in outputs[i] and not "grid" in outputs[i] and not "outx" in outputs[i]: # preceding layer is default out
                # for edge in [edge_list_out[i]]:
                for edge in edge_list_out:
                    mylayer = "hidden_outx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "hidden" in outputs[i] and "outx" in outputs[i]: # preceding layer is cloned input
                # for edge in [edge_list_out[i]]:
                for edge in edge_list_out:
                    mylayer = "hidden_outx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "hidden" in outputs[i] and "grid" in outputs[i]:
                # for edge in [edge_list_out[i]]:
                for edge in edge_list_out:
                    mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "linear" in outputs[i]:
                mylayer = "linear_hidden_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "identity" in outputs[i]:
                mylayer = "identity_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]

            self.hidden_ct += 1

        self.sum_ct += 1

        return anngraph
    def duplicate_sample(self, model, anngraph, layername): # TODO: add linear layer for each spline edge added

        rng = np.random.default_rng()
        
        self.update_preceding_layer(anngraph)
        self.update_description(anngraph)
        nodename = self.get_connected_layer(anngraph, layername)
        inputs, outputs = self.get_in_out_layers(anngraph, nodename)
        newlayers = []
        edge_list_in = [str(rng.integers(low=4, high=64)) for _ in range(len(inputs))]
        for i in range(len(inputs)):
            if "hidden" in inputs[i] and not "grid" in inputs[i] and not "inx" in inputs[i]: # preceding layer is default input # TODO: the first two cases need to be managed correctly.
                # for edge in [edge_list_in[i]]:
                for edge in [edge_list_in[i]]:
                    max_domain = max(model.layers[self.preceding_layer[inputs[i]][0]].std + model.layers[self.preceding_layer[inputs[i]][0]].sum, 1)
                    mylayer = "hidden_inx_{}_{}".format(self.hidden_ct, edge )
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True, 'max_domain':max_domain})

            elif "hidden" in inputs[i] and "inx" in inputs[i]: # preceding layer is cloned input
                # extract type
                # for edge in [edge_list_in[i]]:
                for edge in [edge_list_in[i]]:
                    max_domain = max(model.layers[self.preceding_layer[inputs[i]][0]].std + model.layers[self.preceding_layer[inputs[i]][0]].sum, 1)                   
                    mylayer = "hidden_inx_{}_{}".format(self.hidden_ct, edge )
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True, 'max_domain':max_domain})
            
            elif "hidden" in inputs[i] and "grid" in inputs[i]:
                # for edge in [edge_list_in[i]]:
                for edge in [edge_list_in[i]]:
                    max_domain = max(model.layers[self.preceding_layer[inputs[i]][0]].std + model.layers[self.preceding_layer[inputs[i]][0]].sum, 1)
                    mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True, 'max_domain':max_domain})
            elif "linear" in inputs[i]:
                for edge in [edge_list_in[i]]:
                    mylayer = "hidden_linear_{}".format(self.hidden_ct)
                    newlayers.append(mylayer)
                    anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            # elif "identity" in inputs[i]:
            #     mylayer = "identity_grid_{}".format(self.hidden_ct)
            #     newlayers.append(mylayer)
            #     anngraph[self.preceding_layer[inputs[i]][0]].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})

            self.hidden_ct += 1

        # connect the new layers to the sum layer
        sumlayer = "sum_{}".format(self.sum_ct)
        for i in range(len(newlayers)):
            anngraph[newlayers[i]] = [{'layer_name':sumlayer, 'num_inputs':len(newlayers)}]
        # connect the sum layer to new layers

        num_hidden = len(newlayers)
        anngraph[sumlayer] = []
        newlayers = []

        # for edge in [*[str(np.random.randint(5, 51)) for _ in range(1)]]:
        for edge in ["linear", *[str(rng.integers(low=4, high=64)) for _ in range(1)]]:
            if edge == 'linear':
                mylayer = "hidden_linear_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                continue
            elif edge == 'identity':
                mylayer = "identity_grid_{}".format(self.hidden_ct)
                newlayers.append(mylayer)
                anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                continue
            mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
            newlayers.append(mylayer)
            anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})

        self.sum_ct += 1

        for i in range(len(newlayers)):
            anngraph[newlayers[i]] = [{'layer_name':'sum_{}'.format(self.sum_ct), 'num_inputs':2, 'deletable':True}]

        #connect the sum layer to outputs
        edge_list_out = [str(rng.integers(low=4, high=64)) for _ in range(len(outputs))]
        self.hidden_ct += 1
        newlayers = []
        anngraph['sum_{}'.format(self.sum_ct)] = []

        self.update_preceding_layer(anngraph)
        for i in range(len(outputs)):            
            if "hidden" in outputs[i] and not "grid" in outputs[i] and not "outx" in outputs[i]: # preceding layer is default out
                # for edge in [edge_list_out[i]]:
                for edge in [edge_list_out[i]]:
                    mylayer = "hidden_outx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "hidden" in outputs[i] and "outx" in outputs[i]: # preceding layer is cloned input
                # for edge in [edge_list_out[i]]:
                for edge in [edge_list_out[i]]:
                    mylayer = "hidden_outx_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "hidden" in outputs[i] and "grid" in outputs[i]:
                # for edge in [edge_list_out[i]]:
                for edge in [edge_list_out[i]]:
                    mylayer = "hidden_grid_{}_{}".format(self.hidden_ct, edge)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            elif "linear" in outputs[i]:
                for edge in [edge_list_out[i]]:
                    mylayer = "hidden_linear_{}".format(self.hidden_ct)
                    newlayers.append(mylayer)
                    anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
                    anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]
            # elif "identity" in outputs[i]:
            #     mylayer = "identity_grid_{}".format(self.hidden_ct)
            #     newlayers.append(mylayer)
            #     anngraph['sum_{}'.format(self.sum_ct)].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            #     anngraph[mylayer] = [{'layer_name': anngraph[outputs[i]][0]['layer_name'], 'num_inputs': 1, 'deletable':True}]

            self.hidden_ct += 1

        self.sum_ct += 1

        return anngraph

    def update_attributes(self):
        # # Remove keys that are layers to delete
        # self.anngraph = {k: v for k, v in self.anngraph.items() if k not in layers_to_delete}
        # # Remove connections to layers to delete
        # for k in self.anngraph:
        #     self.anngraph[k] = [conn for conn in self.anngraph[k] if conn['layer_name'] not in layers_to_delete]

        # Update internal attributes
        self.update_preceding_layer(self.anngraph)
        self.update_description(self.anngraph)
        return self.anngraph
def build_main_edge_list(anngraph):

    nodes = set()
    main_edge_list = []
    anngraph_copy = {}
    for source_layer, connections in anngraph.items():
        if 'input' in source_layer:
            continue
        else:
            anngraph_copy[source_layer] = connections
    
    # Identify nodes
    for source_layer, connections in anngraph_copy.items():
        if (re.search(r'sum_\d+', source_layer) 
            or re.search(r'sum_out_\d+', source_layer) or re.search(r'sum_in_\d+', source_layer)):
            nodes.add(source_layer)
        else:
            continue

    # Map incoming edges to each node
    incoming_nodes = {}
    edges_w_grad = set()
    for node in nodes:
        for source_layer, connections in anngraph_copy.items():
            if (re.search(r'sum_\d+', source_layer) 
                or re.search(r'sum_out_\d+', source_layer) or re.search(r'sum_in_\d+', source_layer)):
                for connection in connections:
                    if 'deletable' not in connection.keys() or connection['deletable'] == False:
                        continue  # Skip connections with deletable == False

                    incoming_nodes[connection['layer_name']] = source_layer
                    edges_w_grad.add(connection['layer_name'])

    #convert nodes_w_grad to list
    edges_w_grad = list(edges_w_grad)
    # Build the main edge list
    for source_layer, connections in anngraph_copy.items():
        if (re.search(r'sum_\d+', source_layer) 
            or re.search(r'sum_out_\d+', source_layer) or re.search(r'sum_in_\d+', source_layer)):
            continue
        elif source_layer not in edges_w_grad:
            continue
        else:
            if not connections:
                myconns = None
            else:
                myconns = connections[0]['layer_name']
            main_edge_list.append({
                'name': source_layer,
                'source': incoming_nodes[source_layer],
                'target': myconns,
            })
    return main_edge_list

def can_delete_edge(edges, edge_to_delete, in_nodes, out_nodes):
    # Edge Deletion Check (Optional): Prevent deleting edges connected to in_nodes or out_nodes
    # for edge in edges:
    #     if edge['name'] == edge_to_delete:
    #         if edge['source'] in in_nodes or edge['target'] in out_nodes:
    #             return False  # Cannot delete edge connected to in_nodes or out_nodes
    #         break

    # Build the adjacency list
    adjacency = {}
    edge_exists = False
    for edge in edges:
        source = edge['source']
        target = edge['target']
        edge_name = edge['name']

        if target == None:
            return True  # Skip edges that are not connected to any target

        if edge_name == edge_to_delete:
            edge_exists = True
            continue  # Skip adding this edge to the adjacency list

        adjacency.setdefault(source, []).append((target, edge_name))

    if not edge_exists:
        print(f"Edge {edge_to_delete} is triggered by graph simplification.")
        return True  # Edge to delete does not exist

    # For each in_node, check if all out_nodes are reachable
    for in_node in in_nodes:
        visited = set()
        stack = [in_node]

        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)

            # If all out_nodes are visited, we can break early
            if all(out_node in visited for out_node in out_nodes):
                break

            neighbors = adjacency.get(node, [])
            for neighbor_node, edge_name in neighbors:
                if neighbor_node not in visited:
                    stack.append(neighbor_node)

        # Check if all out_nodes are in visited
        if not all(out_node in visited for out_node in out_nodes):
            return False  # Not all out_nodes are reachable from this in_node

    return True  # All out_nodes are reachable from all in_nodes

def exists_input_to_output_path(anngraph):
    """
    Determine if there is at least one directed path from 'input' to 'output' 
    in the given anngraph.

    The graph (anngraph) is a dictionary where each key is a node name and the value
    is a list of dictionaries. Each dictionary in the list represents an outgoing edge,
    with a key 'layer_name' that tells you the name of the target node.

    Returns:
        bool: True if there is a path from 'input' to 'output', False otherwise.
    """
    # Build an adjacency list that includes every node from anngraph.
    adjacency = {}
    for source, connections in anngraph.items():
        for conn in connections:
            # The 'layer_name' field holds the name of the target node.
            target = conn.get('layer_name')
            if target:
                adjacency.setdefault(source, []).append(target)
    
    # Initialize DFS starting from the 'input' node.
    start_node = "input"
    target_node = "output"
    visited = set()   # To keep track of visited nodes and avoid cycles.
    stack = [start_node]  # Use a stack to implement DFS.
    
    while stack:
        current = stack.pop()
        
        # If we reach the target node, then there is a path from input to output.
        if current == target_node:
            return True
        
        # Skip processing if we've already visited this node.
        if current in visited:
            continue
        visited.add(current)
        
        # Add all the neighbors of the current node to the stack.
        for neighbor in adjacency.get(current, []):
            if neighbor not in visited:
                stack.append(neighbor)
    
    # If we exhaust all possible nodes without encountering 'output', no path exists.
    return False



# %%
# load all files from save_data function
def load_data(task_prefix, num_outputs):
    # load the model
    model = DynamicDictNetwork(num_outputs=num_outputs, gridno=defaultgrid, mindomain=mindomain, maxdomain=maxdomain, speed=True, device='cpu')
    # load the anngraph
    with open('{}.json'.format(task_prefix), 'r') as f:
        anngraph = json.load(f)
    model.update_graph(anngraph)
    model.load_state_dict(torch.load('{}.pth'.format(task_prefix)))
    # load the duplicatenode object
    with open('{}.pkl'.format(task_prefix), 'rb') as f:
        duplicatenode = pickle.load(f)
    # load the param_group
    with open('{}_graphnameslist.pkl'.format(task_prefix), 'rb') as f:
        graphnameslist = pickle.load(f)
    # load the frozen layers
    with open('{}_frozen_layers.pkl'.format(task_prefix), 'rb') as f:
        frozen_layers = pickle.load(f)
    shutil.copy('{}regfactorlist.txt'.format(task_prefix), 'taskxregfactorlist.txt')
    return model, anngraph, graphnameslist, duplicatenode, frozen_layers

def save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix = 'taskx'):
    torch.save(model.state_dict(), '{}.pth'.format(task_prefix))
            # save the anngraph to file as dict
    with open('{}.json'.format(task_prefix), 'w') as f:
        json.dump(anngraph, f)
            # save duplicatenode object
    with open('{}.pkl'.format(task_prefix), 'wb') as f:
        pickle.dump(duplicatenode, f)
    # save param_group
    with open('{}_graphnameslist.pkl'.format(task_prefix), 'wb') as f:
        pickle.dump(graphnameslist, f)
    # save the frozen layers
    with open('{}_frozen_layers.pkl'.format(task_prefix), 'wb') as f:
        pickle.dump(frozen_layers, f)
    # simply copy the file taskxregfactorlist.txt
    shutil.copy('taskxregfactorlist.txt', '{}regfactorlist.txt'.format(task_prefix))
    

def set_deletable_false(graph):
    for key in graph:
        value = graph[key]
        if isinstance(value, list):
            for item in value:
                if 'deletable' in item:
                    item['deletable'] = False

    return graph


# %%
def prune_model(model, anngraph, duplicatenodeobj, threshold=3e-2, frozen_layers=None, prune_frac = 0.2):
    #iterate the model and remove the layers that are not in the anngraph
    coeff = 1
    layers_act = []
    for layer in model.layers.keys():
        if 'sum' in layer or 'output' in layer or 'input' in layer or 'identity' in layer:
            continue
        if 'linear' in layer:
            layers_act.append(layer)
        else: 
            if model.layers[layer].acts == None:
                model.layers[layer].get_act()
            model.layers[layer].attribute()
            # print edge_scores with up to 8 decimal places
            # print(f"{layer}: {model.layers[layer].edge_scores[0][0].item():.8f}")
            # if model.layers[layer].edge_scores[0][0] < threshold:
            layers_act.append(layer)

        # sort the layers_act from lowest to higest
    # layers_act = sorted(layers_act, key=lambda x: model.layers[x].edge_scores[0][0].item())
    fraction = prune_frac

    # Apply the filtering process
    edge_scales = {}
    for x in layers_act:
        if 'linear' in x:
            edge_scales[x] = model.layers[x].mean.item()
            continue
        edge_scales[x] = model.layers[x].meanoutrange[0][0].item()

    min_value = min(edge_scales.values())
    max_value = max(edge_scales.values())
    print(f"Min: {min_value}, Max: {max_value}")
    # threshold = min_value + fraction * (max_value - min_value)

    filtered_layers = sorted([layer for layer in layers_act if edge_scales[layer] < threshold], key=lambda x: edge_scales[x])

    # prune_frac_derived = 1 - prune_frac + (duplicatenodeobj.num_new_layers * prune_frac) / len(anngraph.keys())
    # layers_to_prune = layers_act[:int(len(layers_act)*prune_frac_derived)]
    layers_to_prune = filtered_layers
    # Initialize the set of layers to remove
    initial_layers_to_remove = layers_to_prune.copy()
    anngraph_orig = anngraph.copy()
    in_nodes = ['sum_in_0', 'sum_in_1']
    out_nodes = ['sum_out_0', 'sum_out_1', 'sum_out_2', 'sum_out_3','sum_out_4', 'sum_out_5', 'sum_out_6', 'sum_out_7']
    # filter out the frozen layers
    if frozen_layers:
        initial_layers_to_remove = [layer for layer in initial_layers_to_remove if layer not in frozen_layers]
    print(f"Pruning {initial_layers_to_remove} layers")
    for i in range(len(initial_layers_to_remove)):
        # get anngraph keys and store them to set
        if initial_layers_to_remove[i] not in anngraph:
            continue
        # Start the removal process
        layers_to_remove = [initial_layers_to_remove[i]]
        while layers_to_remove:
            if not "sum" in layers_to_remove[0]:
                # Remove the layers from the graph
                # determine if the layers to remove breaks the anngraph
                graphedges = build_main_edge_list(anngraph)
                edge_to_delete = layers_to_remove[0]
                if not can_delete_edge(graphedges, edge_to_delete, in_nodes, out_nodes):
                    print(f"Cannot delete {edge_to_delete}")
                    layers_to_remove.pop(0)
                    continue

            for layer in layers_to_remove:
                anngraph.pop(layer, None)

            # Remove references to these layers in other layers' connections
            for connections in anngraph.values():# in place replacement!
                connections[:] = [conn for conn in connections if conn['layer_name'] not in layers_to_remove]

            # Build a set of layers that have incoming edges
            layers_with_incoming = set()
            for connections in anngraph.values():
                for conn in connections:
                    layers_with_incoming.add(conn['layer_name'])

            # Find layers with no outgoing edges
            layers_to_delete = set(
                layer for layer in anngraph
                if not anngraph[layer]
            )
            # Find layers with no incoming edges
            all_layers = set(anngraph.keys())
            layers_no_incoming = all_layers - layers_with_incoming
            layers_no_incoming.discard('input')  

            layers_to_delete.update(layers_no_incoming)
            # Prepare for the next iteration
            layers_to_remove = list(layers_to_delete)

        # get the difference of keys of the anngraph_keys and set of keys of the anngraph
    layers_to_prune = list(set(anngraph_orig.keys()) - set(anngraph.keys()))
        
        # remove the layers
    for layer in layers_to_prune:
        del model.layers[layer]
        # for key in anngraph.keys():
        #     anngraph[key] = [item for item in anngraph[key] if item['layer_name'] != layer]

    # remove the layers from the anngraph
    duplicatenodeobj.anngraph = anngraph
    anngraph = duplicatenodeobj.update_attributes()

    model.update_graph(anngraph)

    # model.delete_layers(layers_to_prune)

    return anngraph


# %%
def prune_model_iter(model, anngraph, duplicatenodeobj, taskno, stop_inaccuracy, num_outputs, in_nodes, out_nodes, class_weights, ascending = False, graphnameslist = None, acc_drop_frac = 0.001, patience_accuracy = None, freeze_prev_layers=True, force_100=False, fine_tune_frozen = True, allow_io_deletes = False, disable_sum_bias = True, ignore_indices=None):
    #iterate the model and remove the layers that are not in the anngraph
    global dynamic_stop_lr_index
    global regfactor
    frozen_layers = []
    for i, task in enumerate(graphnameslist):
        for layer in task:
            frozen_layers.append(layer)

    current_inaccuracy = 0
    inaccuracy_m1 = None
    mean_param_frozen_layers = get_mean_param(graphnameslist)

    if freeze_prev_layers and fine_tune_frozen:
        freeze_prev_layers = False

    if force_100 == True:
        stop_inaccuracy = 0
    # else:
    #     stop_inaccuracy = start_inaccuracy+acc_drop_frac-start_inaccuracy*acc_drop_frac

    start_div = 1e6
    hypoth_index = 1e6
    # stop_lr_list = [1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5]
    stop_lr_list = [1e-3, 5e-4] 
    while True: 
        if inaccuracy_m1 == None:
            inaccuracy_m1 = current_inaccuracy
        elif current_inaccuracy <= inaccuracy_m1:
            dynamic_stop_lr_index = max(dynamic_stop_lr_index - 1,0)
        else:
            dynamic_stop_lr_index = min(dynamic_stop_lr_index + 1,len(stop_lr_list)-1)

        if hypoth_index > 0:
            if current_inaccuracy > stop_inaccuracy and hypoth_index > 1: # reload previous model
                model, anngraph, graphnameslist, duplicatenodeobj, frozen_layers= load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs)
                start_div *= 2
            elif current_inaccuracy > stop_inaccuracy and hypoth_index == 1: # reload previous model
                # model, anngraph, graphnameslist, duplicatenodeobj, frozen_layers = load_data(task_prefix='task'+strtasknum), num_outputs=num_outputs)
                print("Stopping pruning. Inaccuracy is still high.")
                return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy 
            else:
                start_div = 1e6
            save_data(model, anngraph, duplicatenodeobj, graphnameslist, frozen_layers, task_prefix='task'+str(taskno))
            test_accuracy_saved(model, datasets_train_buf, device='cpu') # batch size is hard coded
            layers_act = []
            for layer in model.layers.keys():
                if 'sum' in layer or 'output' in layer or 'input' in layer or 'identity' in layer:
                    continue
                if 'linear' in layer:
                    layers_act.append(layer)
                else: 
                    if model.layers[layer].acts == None:
                        model.layers[layer].get_act()
                    # model.layers[layer].attribute()
                    # print edge_scores with up to 8 decimal places
                    # print(f"{layer}: {model.layers[layer].edge_scores[0][0].item():.8f}")
                    # if model.layers[layer].edge_scores[0][0] < threshold:
                    layers_act.append(layer)

                # sort the layers_act from lowest to higest
            # layers_act = sorted(layers_act, key=lambda x: model.layers[x].edge_scores[0][0].item())

            # Apply the filtering process
            edge_scales = {}
            for x in layers_act:
                if 'linear' in x:
                    edge_scales[x] = model.layers[x].std.item()
                    continue
                edge_scales[x] = model.layers[x].edge_actscale[0][0].item()

            # check if edge_scales is empty
            if not edge_scales:
                print("No more layers to prune. Edge scales is empty.")
                return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy
            min_value = min(edge_scales.values())
            max_value = max(edge_scales.values())
            print(f"Min: {min_value}, Max: {max_value}")
            # threshold = min_value + fraction * (max_value - min_value)

            if ascending:
                filtered_layers = sorted([layer for layer in layers_act], key=lambda x: edge_scales[x])
            else:
                filtered_layers = sorted([layer for layer in layers_act], key=lambda x: edge_scales[x], reverse=True)
            
            model = set_to_speed(model)     
            # prune_frac_derived = 1 - prune_frac + (duplicatenodeobj.num_new_layers * prune_frac) / len(anngraph.keys())
            # layers_to_prune = layers_act[:int(len(layers_act)*prune_frac_derived)]
            layers_to_prune = filtered_layers
            # Initialize the set of layers to remove
            initial_layers_to_remove = layers_to_prune.copy()
            anngraph_orig = anngraph.copy()
            # filter out the frozen layers
            if frozen_layers:
                initial_layers_to_remove = [layer for layer in initial_layers_to_remove if layer not in frozen_layers]
            
            # attempt to prune len(initial_layers_to_remove) // start_div layers
            hypoth_index = max(len(initial_layers_to_remove) // start_div, 1)
            print(f"Pruning {initial_layers_to_remove[:hypoth_index]} layers")
            for layer_remove in initial_layers_to_remove[:hypoth_index]:
                # get anngraph keys and store them to set
                if layer_remove not in anngraph:
                    continue
                # Start the removal process
                layers_to_remove = [layer_remove]
                while layers_to_remove:
                    if not "sum" in layers_to_remove[0]:
                        # Remove the layers from the graph
                        # determine if the layers to remove breaks the anngraph
                        graphedges = build_main_edge_list(anngraph)
                        edge_to_delete = layers_to_remove[0]

                        if allow_io_deletes:
                            pass

                        else: 
                            if not can_delete_edge(graphedges, edge_to_delete, in_nodes, out_nodes):
                                print(f"Cannot delete {edge_to_delete}")
                                # get next element of initial_layers_to_remove
                                initial_layers_to_remove.pop(0)
                                # check first if the list is empty
                                if not initial_layers_to_remove:
                                    break
                                layers_to_remove = [initial_layers_to_remove[0]]
                                print(f"Pruning new {layers_to_remove} layers")
                                continue

                        if not disable_sum_bias:
                            for layer in layers_to_remove:
                                # add the mean attribute of the layer to the bias of the next layer
                                if anngraph[layer]:
                                    with torch.no_grad():
                                        model.layers[anngraph[layer][0]['layer_name']].bias += model.layers[layer].mean.item() / regfactor


                                           
                    elif "sum_in" in initial_layers_to_remove[0] or "sum_out" in initial_layers_to_remove[0] or "input" in initial_layers_to_remove[0]:
                        initial_layers_to_remove.pop(0)
                        # check first if the list is empty
                        if not initial_layers_to_remove:
                            break
                        layers_to_remove = [initial_layers_to_remove[0]]
                        print(f"Pruning new {layers_to_remove} layers")
                        continue   
                        
                    for layer in layers_to_remove:
                        anngraph.pop(layer, None)

                    # Remove references to these layers in other layers' connections
                    for connections in anngraph.values():# in place replacement!
                        connections[:] = [conn for conn in connections if conn['layer_name'] not in layers_to_remove]

                    # Build a set of layers that have incoming edges
                    layers_with_incoming = set()
                    for connections in anngraph.values():
                        for conn in connections:
                            layers_with_incoming.add(conn['layer_name'])

                    # Find layers with no outgoing edges
                    layers_to_delete = set(
                        layer for layer in anngraph
                        if not anngraph[layer]
                    )
                    # filter layers_to_delete that contains sum_in
                    layers_to_delete = [layer for layer in layers_to_delete if not "sum_in" in layer]
                    layers_to_delete = set(layers_to_delete)
                    # Find layers with no incoming edges
                    all_layers = set(anngraph.keys())
                    layers_no_incoming = all_layers - layers_with_incoming
                    
                    layers_no_incoming.discard('input')
                    # filter layers_no_incoming that contains sum_out
                    layers_no_incoming = [layer for layer in layers_no_incoming if not "sum_out" in layer]  
                    layers_no_incoming = set(layers_no_incoming)

                    layers_to_delete.update(layers_no_incoming)
                    # Prepare for the next iteration
                    layers_to_remove = list(layers_to_delete)

                    # Ensure layers_to_remove is a list
                    if not isinstance(layers_to_remove, list):
                        layers_to_remove = []

                    # Filter layers_to_remove safely
                    layers_to_remove = [layer for layer in layers_to_remove if layer not in frozen_layers] if layers_to_remove else []

                # break the loop if the initial_layers_to_remove is empty
                if not initial_layers_to_remove:
                    break
                
                # get the difference of keys of the anngraph_keys and set of keys of the anngraph

            # return if the initial_layers_to_remove is empty
            if not initial_layers_to_remove:
                print("No more layers to prune.")
                return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy

            layers_to_prune = [
                l for l in (set(anngraph_orig.keys()) - set(anngraph.keys())) if l in model.layers
            ]
            # check first if anngraph has path from input to output
            
            if not exists_input_to_output_path(anngraph):
                print("No path from input to output. Stopping pruning.")   
                return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy
                
                # remove the layers
            for layer in layers_to_prune:
                del model.layers[layer]
                # for key in anngraph.keys():
                #     anngraph[key] = [item for item in anngraph[key] if item['layer_name'] != layer]

            # remove the layers from the anngraph
            duplicatenodeobj.anngraph = anngraph
            anngraph = duplicatenodeobj.update_attributes()
            # check if anngraph contains frozen_layers

            # filter prunable layers:
            allprune = []
            for layername in anngraph.keys():
                if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
                    continue
                else: 
                    allprune.append(layername)

            # get the set intersection between allprune and frozen_layers
            current_layers = list(set(allprune) - set(frozen_layers))
            
            if get_mean_param([current_layers]) < mean_param_frozen_layers:
                print("Less params for current task, increasing chances of overfitting. Stopping pruning.")
                return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy
        
            model.update_graph(anngraph, frozen_layers=frozen_layers)
            # train the model if tested inaccuracy is greater than the stop_inaccuracy
            current_inaccuracy = test_inaccuracy(model, datasets_val_buf, device='cpu')
            # if current_inaccuracy > stop_inaccuracy:
            if current_inaccuracy > 0.:
                print("needs training with inaccuracy of {}".format(current_inaccuracy))
                current_inaccuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights, num_epochs=num_epochs, stop_lr=stop_lr_list[dynamic_stop_lr_index], lamb=0, regcoeff=regcoeff, device='cpu', graphnameslist = graphnameslist, patience_accuracy=patience_accuracy, freeze_prev_layers=freeze_prev_layers, target_accuracy=max(0.6,1-stop_inaccuracy), ignore_indices=ignore_indices)
            # set stop_inaccuracy
            stop_inaccuracy = min(current_inaccuracy+acc_drop_frac-current_inaccuracy*acc_drop_frac, stop_inaccuracy)
            if not current_inaccuracy > stop_inaccuracy:
                # save
                save_data(model, anngraph, duplicatenodeobj, graphnameslist, frozen_layers, task_prefix='task'+str(taskno))
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')     
        else: 
            break
    return *load_data(task_prefix='task'+str(taskno), num_outputs=num_outputs), stop_inaccuracy # TODO: refactor num_outputs
def add_through_network(model, duplicatenode, anngraph):

    rng = np.random.default_rng()

    duplicatenode.update_preceding_layer(anngraph)
    duplicatenode.update_description(anngraph)

    # iterate layers that contains the string "sum_in" and append the new layers
    newlayers = []
    for key in list(anngraph.keys()):
        if 'sum_in' in key:
            mylayer = "hidden_inx_{}_{}".format(duplicatenode.hidden_ct, rng.integers(low=4, high=64))
            anngraph[key].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            duplicatenode.hidden_ct += 1
            newlayers.append(mylayer)

    # connect the new layers to the sum layer
    duplicatenode.sum_ct += 1

    sumlayer = "sum_{}".format(duplicatenode.sum_ct)

    for i in range(len(newlayers)):
        anngraph[newlayers[i]] = [{'layer_name':sumlayer, 'num_inputs':len(newlayers)}]
    
    anngraph[sumlayer] = []
    for key in list(anngraph.keys()):
        if 'sum_out' in key:
            mylayer = "hidden_outx_{}_{}".format(duplicatenode.hidden_ct, rng.integers(low=4, high=64))
            duplicatenode.hidden_ct += 1
            anngraph[sumlayer].append({'layer_name':mylayer, 'num_inputs':1, 'deletable':True})
            anngraph[mylayer] = [{'layer_name':key, 'num_inputs':duplicatenode.layer_description[key]['num_inputs'] + 1, 'deletable':True}]

    # for next usage
    duplicatenode.sum_ct += 1
    duplicatenode.hidden_ct += 1
    
    model.update_graph(anngraph)

    return anngraph


# %%

def combine_datasets(current_train, current_test, incoming_train, incoming_test):
    """
    Combines 50% of the current training and test datasets with the incoming datasets.

    Args:
        current_train (Dataset): Current training dataset.
        current_test (Dataset): Current test dataset.
        incoming_train (Dataset): Incoming training dataset.
        incoming_test (Dataset): Incoming test dataset.

    Returns:
        tuple: A tuple containing:
            - new_train_dataset (Dataset): Combined training dataset
            - new_test_dataset (Dataset): Combined test dataset
            - class_weights (Tensor): Weight tensor for cross-entropy loss with size 10
            - ignore_indices (list): List of class indices not present in the dataset
    """
    def sample_half(dataset, num_samples):
        """Sample 50% of the data points from the dataset."""
        indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
        return Subset(dataset, indices)

    # If current datasets are not provided, return incoming datasets
    if current_train is None and current_test is None:
        # Calculate class weights for incoming dataset only
        labels = [y.item() for _, y in incoming_train]
        
        # Create class_counts tensor with entries for all 10 digit classes
        class_counts = torch.ones(10) * 1e-6  # Small constant to avoid division by zero
        
        # Update counts for classes that are present in the dataset
        for label in labels:
            class_counts[label] += 1
            
        # Calculate inverse frequency weights
        class_weights = 1.0 / class_counts.float()

        # Set weight for missing classes to 1/num_classes (1/10 = 0.1)
        num_classes = 10
        reciprocal_num_classes = 1.0 / num_classes
        
        # Identify classes not present in the dataset (count equals 1e-6)
        ignore_indices = [i for i in range(10) if abs(class_counts[i] - 1e-6) < 1e-5]
        
        # For missing classes, set weight to reciprocal of number of classes
        for idx in ignore_indices:
            class_weights[idx] = reciprocal_num_classes
        
        # clamp the weights for existing classes
        class_weights = torch.clamp(class_weights, max=100.0)
        
        # Normalize weights
        class_weights = class_weights / class_weights.sum() * 10
        
        return incoming_train, incoming_test, class_weights, ignore_indices

    # Resample 50% of current datasets
    resampled_current_train = sample_half(current_train, len(current_train) // 2)
    resampled_current_test = sample_half(current_test, len(current_train) // 2)

    # Combine with incoming datasets
    new_train_dataset = ConcatDataset([incoming_train, resampled_current_train])
    new_test_dataset = ConcatDataset([incoming_test, resampled_current_test])
    
    # Calculate class weights based on the combined training dataset
    # First, gather all labels from the incoming dataset
    incoming_labels = [y.item() for _, y in incoming_train]
    
    # For the resampled dataset, we need to extract through its indices
    if isinstance(resampled_current_train, Subset) and len(resampled_current_train) > 0:
        resampled_labels = [current_train[idx][1].item() for idx in resampled_current_train.indices]
    else:
        resampled_labels = []
    
    # Combine labels
    all_labels = incoming_labels + resampled_labels
    
    # Initialize class_counts for all 10 digit classes
    class_counts = torch.ones(10) * 1e-6  # Small constant to avoid division by zero
    
    # Count class frequencies
    for label in all_labels:
        class_counts[label] += 1
    
    # Calculate inverse frequency weights (1/frequency)
    class_weights = 1.0 / class_counts.float()
    
    # Set weight for missing classes to 1/num_classes (1/10 = 0.1)
    num_classes = 10
    reciprocal_num_classes = 1.0 / num_classes
    
    # Identify classes not present in the dataset (count equals 1e-6)
    ignore_indices = [i for i in range(10) if abs(class_counts[i] - 1e-6) < 1e-5]
    
    # For missing classes, set weight to reciprocal of number of classes
    for idx in ignore_indices:
        class_weights[idx] = reciprocal_num_classes
    
    # Normalize weights
    class_weights = class_weights / class_weights.sum() * 10
    
    # Clip weights to maximum value for existing classes
    class_weights = torch.clamp(class_weights, max=100.0)
    
    return new_train_dataset, new_test_dataset, class_weights, ignore_indices

# %%

def set_to_speed(model):
    for layer in model.layers.keys():
        # return name of class
        if layer == "output" or layer == "input" or "identity" in layer:
            continue
        else:
            if 'linear' in layer or "sum" in layer:
                model.layers[layer].set_speed()
            else:
                model.layers[layer].speed()
    return model

def get_attributes(model):
    for layer in model.layers.keys():
        # return name of class
        if layer == "output"  or layer == "input" or "identity" in layer:
            continue
        else:
            model.layers[layer].undo_speed()
    return model

# %%
def get_mean_param(graphnameslist):
    """
    Compute the overall mean of the sub-list sums extracted from graphnameslist.
    
    For each sub-list in graphnameslist:
      - For each string element:
          a. If the string contains "linear", assign the value 1.
          b. Otherwise, split the string on '_' and convert the last segment into a float.
      - Compute the mean of these values.
      
    Finally, return the mean of these sub-list sums.
    """
    sublist_means = []  # List to store the mean value from each sub-list

    # Process each sub-list in the provided graphnameslist
    for sublist in graphnameslist:
        values = []  # List to store the numbers extracted from each string in the sub-list
        for element in sublist:
            if "linear" in element:
                # If the string contains "linear", we use 1 as its value.
                num = 1
            else:
                # Otherwise, split the string by '_' and take the last segment as the number.
                parts = element.split('_')
                try:
                    num = float(parts[-1])
                except ValueError:
                    # In case the last part is not a valid number, default to 0.
                    num = 0
            values.append(num)
        
        # Compute the mean for the current sub-list if it contains elements
        if values:
            sublist_mean = sum(values)
            sublist_means.append(sublist_mean)
    
    # Compute the overall mean from the sub-list means
    if sublist_means:
        overall_mean = sum(sublist_means) / len(sublist_means)
        return overall_mean
    else:
        return 0

# %%

class CustomReduceLROnPlateau(ReduceLROnPlateau):
    def __init__(self, optimizer, mode='min', factor=0.5, patience=3,
                 verbose=False, threshold=1e-4, threshold_mode='rel',
                 cooldown=0, min_lr=0, eps=1e-8):
        super(CustomReduceLROnPlateau, self).__init__(
            optimizer, mode=mode, factor=factor, patience=patience,
            threshold=threshold, threshold_mode=threshold_mode,
            cooldown=cooldown, min_lr=min_lr, eps=eps
        )

    def step(self, metrics, gain, incr, epoch=None):
        # Update the 'alpha' parameter in each optimizer parameter group
        for param_group in self.optimizer.param_groups:
            # compare if alpha is greater than 1e-3
            if param_group['alpha'] > 1e-3:
                param_group['alpha'] = gain*param_group['myregfactor']
                # increment the myregfactor
                param_group['myregfactor'] += incr

        # Call the base class step to update the learning rate 'lr' based on the monitored metric
        super(CustomReduceLROnPlateau, self).step(metrics, epoch)

# %%
class ListDataset(Dataset):
    """Wraps a list of samples into a PyTorch Dataset."""
    def __init__(self, data_list: List[Any]):
        self.data = list(data_list)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Any:
        return self.data[idx]

def task_aware_reservoir_update(
    memory: dict,  # Use lowercase dict instead of Dict
    incoming_dataset,
    task_id,
    memory_size: int
):
    """
    Updates a task‐aware reservoir buffer treating each incoming_dataset as a new task.

    Args:
        memory: dict mapping task_id -> list of samples (the current buffer state).
        incoming_dataset: Dataset of new samples for task `task_id`.
        task_id: identifier for the incoming task (could be int, str, etc.).
        memory_size: total capacity of the buffer.

    Returns:
        Updated memory dict with each task’s list of samples and also class_weights tensor and ignore_indices list.
    """
    # 1. Determine the new total number of tasks
    existing_tasks = set(memory.keys())
    if len(existing_tasks) == 0:
        print("Only one task in memory, no need to update.")
        memory[task_id] = list(incoming_dataset)

        # Compute class_weights and ignore_indices for the single task
        # --- new: compute class_weights and ignore_indices from the updated memory ---
        # flatten all samples in memory
        all_samples = [s for samples in memory.values() for s in samples]
        labels = [y for _, y in all_samples]
        num_classes = 10
        # initialize counts
        class_counts = torch.ones(num_classes) * 1e-6
        for lbl in labels:
            class_counts[lbl] += 1

        # inverse-frequency weights
        class_weights = 1.0 / class_counts.float()

        # handle missing classes
        
        reciprocal = 1.0 / num_classes
        ignore_indices = [i for i in range(num_classes)
                        if abs(class_counts[i] - 1e-6) < 1e-5]
        for idx in ignore_indices:
            class_weights[idx] = reciprocal

        # normalize and clamp
        class_weights = class_weights / class_weights.sum() * num_classes
        class_weights = torch.clamp(class_weights, max=100.0)
        ##################################################################
        return memory, class_weights, ignore_indices
    # If there are multiple tasks, proceed with the reservoir update
    all_tasks = {task_id} # task_id starts from zero
    T = len(all_tasks)

    # 2. Compute per‐task quota
    per_task_quota = memory_size // T  # floor division :contentReference[oaicite:7]{index=7}

    # 3. Shrink existing tasks’ reservoirs if needed
    for t in existing_tasks:
        samples = memory[t]
        if len(samples) > per_task_quota:
            # uniformly drop excess samples :contentReference[oaicite:8]{index=8}
            memory[t] = random.sample(samples, per_task_quota)
    # 4. Fill the incoming task’s reservoir up to the quota
    incoming_samples = list(incoming_dataset)
    # if len(incoming_samples) > per_task_quota: # simply append incoming dataset
    #     incoming_samples = random.sample(incoming_samples, per_task_quota)
    memory[task_id] = incoming_samples

    # --- new: compute class_weights and ignore_indices from the updated memory ---
    # flatten all samples in memory
    all_samples = [s for samples in memory.values() for s in samples]
    labels = [y for _, y in all_samples]
    num_classes = 10
    # initialize counts
    class_counts = torch.ones(num_classes) * 1e-6
    for lbl in labels:
        class_counts[lbl] += 1

    # inverse-frequency weights
    class_weights = 1.0 / class_counts.float()

    # handle missing classes
    
    reciprocal = 1.0 / num_classes
    ignore_indices = [i for i in range(num_classes)
                      if abs(class_counts[i] - 1e-6) < 1e-5]
    for idx in ignore_indices:
        class_weights[idx] = reciprocal

    # normalize and clamp
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights = torch.clamp(class_weights, max=100.0)

    return memory, class_weights, ignore_indices

# %%

def build_network_graph(num_inputs, num_outputs, maxdomain):
    anngraph = {}
    
    # 1. Define the input entries
    # The 'input' key points to a list of nodes. Each node leads to a sum_in_i node.
    anngraph['input'] = []
    for i in range(num_inputs):
        anngraph['input'].append({
            'layer_name': f'sum_in_{i}',
            'num_inputs': 1,
            'vector_position': i
        })
    
    # 2. For each input dimension, define sum_in_i and hidden_in_ix nodes
    for i in range(num_inputs):
        # sum_in_i -> hidden_in_ix
        anngraph[f'sum_in_{i}'] = [{
            'layer_name': f'hidden_in_{i}x',
            'num_inputs': 1,
            'deletable': True,
            'maxdomain':maxdomain,
        }]
        
        # hidden_in_ix -> sum_0
        # sum_0 expects num_inputs total connections (one from each hidden_in_ix)
        anngraph[f'hidden_in_{i}x'] = [{
            'layer_name': 'sum_0',
            'num_inputs': num_inputs,
            'deletable': True,
            'maxdomain':maxdomain,
        }]

    # 3. Define sum_0 connections to hidden_out_jx layers
    # For each output dimension, sum_0 leads to hidden_out_jx
    anngraph['sum_0'] = []
    for j in range(num_outputs):
        anngraph['sum_0'].append({
            'layer_name': f'hidden_out_{j}x',
            'num_inputs': 1,
            'deletable': True,
        })
    
    # 4. For each output dimension, define hidden_out_jx and sum_out_j nodes
    for j in range(num_outputs):
        # hidden_out_jx -> sum_out_j
        anngraph[f'hidden_out_{j}x'] = [{
            'layer_name': f'sum_out_{j}',
            'num_inputs': 1,
            'deletable': True,
            'maxdomain':maxdomain,
        }]
        
        # sum_out_j -> output
        # The output expects num_outputs total connections (one from each sum_out_j)
        anngraph[f'sum_out_{j}'] = [{
            'layer_name': 'output',
            'num_inputs': num_outputs,
            'vector_position': j
        }]
    
    return anngraph

# %%
def grow_network(model, dataset, largedifflayer, anngraph):
    test_accuracy_saved(model, dataset, device='cpu')
    for layer in largedifflayer:
        anngraph = duplicatenode.duplicate_sample(model,anngraph, layer)
        model.update_graph(anngraph)
    
    return anngraph

# %%

# %%
def save_confusion_matrix(model, dataset, class_names=None, device='cpu', filename='confusion_matrix.png'):
    """
    Compute, visualize and save the confusion matrix for a classification model.
    
    Args:
        model (nn.Module): The classification model to evaluate
        dataset (Dataset): Dataset to evaluate on
        class_names (list, optional): List of class names for labeling. If None, indices will be used.
        device (str): Device to run the model on ('cpu' or 'cuda')
        filename (str): File path to save the confusion matrix image
        
    Returns:
        numpy.ndarray: The confusion matrix
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    import pandas as pd
    import os
    
    # Put model in evaluation mode
    model.to(device)
    model.eval()
    
    # Collect all predictions and targets
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=min(len(dataset), 128), shuffle=False):
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            # Move predictions and targets to CPU and convert to numpy arrays
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Compute confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    # Determine the number of classes
    num_classes = cm.shape[0]
    
    # If class_names not provided, use indices
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    
    # Create a figure
    plt.figure(figsize=(10, 8))
    
    # Create a heatmap
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    
    # Add labels and title
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    # Ensure directory exists for both PNG and CSV files
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    
    # Save figure as PNG
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    
    # Save confusion matrix as CSV
    csv_filename = os.path.splitext(filename)[0] + '.csv'
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(csv_filename)
    
    print(f"Confusion matrix saved to {filename}")
    print(f"Confusion matrix data saved to {csv_filename}")
    
    return cm
# %%

print("test")
defaultgrid=4
num_inputs = 64
num_outputs = 10
mindomain = 0
# maxdomain = 64 # too big?
maxdomain = 32
model = DynamicDictNetwork(num_outputs=num_outputs, gridno=defaultgrid, mindomain=mindomain, maxdomain=maxdomain, speed=True, device='cpu')

print("test")
# %%
# Define the network structure
anngraph = build_network_graph(num_inputs, num_outputs, maxdomain)

# %%
model.update_graph(anngraph)
duplicatenode = DuplicateNode(anngraph, default_grid=defaultgrid)


# %%
# build param_group
base_lr = 1e-3
graphnameslist = []
# for layername in anngraph.keys():
#     if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
#         continue
#     graphnameslist[0].append(layername)


# %% [markdown]
#  * All model updates have their parameters reset to small initial values

# %%
######
# this code has higher patience and training alpha to check if this will lessen catastrophic forgetting.
######
logfile = open("digits_0.txt", "w")

toplayers = 1
regcoeff = 0
patience = 2
best_accuracy = 1e6 # large number if loss is used
max_training_iters = 50
growcoeff = 1/50
largedifflayer = ['a']
min_difference = 0.01 
prune_frac = 2e-2
prune_threshold = 2e-2
in_nodes = []
for i in range(num_inputs):
    in_nodes.append('sum_in_'+str(i))
out_nodes = []
for i in range(num_outputs):
    out_nodes.append('sum_out_'+str(i))
current_accuracy = 1
growpruneiter = 5
tasknum = 0
num_epochs = int(1e4)
target_accuracy = 1-(1/2**5)
patience_accuracy = None
frozen_layers = []
dynamic_stop_lr_index_orig = 1
dynamic_stop_lr_index = dynamic_stop_lr_index_orig
memory_size = 100

model = set_to_speed(model)

datasets_train_buf = {}
datasets_val_buf = {}

datasets_train_buf, class_weights_train, ignore_indices_train = task_aware_reservoir_update(datasets_train_buf, datasets_train[tasknum], task_id=tasknum, memory_size=memory_size)
datasets_val_buf, class_weights_val, ignore_indices_val = task_aware_reservoir_update(datasets_val_buf, datasets_val[tasknum], task_id=tasknum, memory_size=memory_size)
# datasets_train_buf, datasets_val_buf, class_weights, ignore_indices = combine_datasets(None, None, datasets_train[tasknum], datasets_val[tasknum])
# datasets_train_buf, datasets_val_buf = datasets_train[tasknum], datasets_val[tasknum]
acc_drop_frac = 0.001
itergrad = 1
regfactor = 1
stop_inaccuracy = 1.0
# clear taskxregfactorlist.txt by deleting the file
if os.path.exists("taskxregfactorlist.txt"):
    os.remove("taskxregfactorlist.txt")

for cta in range(growpruneiter):
    if cta > 0:
        anngraph = add_through_network(model, duplicatenode, anngraph)
    no_improvement_count = 0
    for ct in range(max_training_iters):
        start_time = time.time()
        if patience > no_improvement_count:
            print(f"Arch Current inacc: {current_accuracy}")
            # update the parameter group
            
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            model, largedifflayer = calculate_layer_output_difference(model, datasets_train_buf, datasets_val_buf, regcoeff=regcoeff, class_weights=class_weights_train, ignore_indices=ignore_indices_train)
            print(f"Layers with the largest difference: {largedifflayer[:toplayers]}")
            anngraph = grow_network(model, datasets_train_buf, largedifflayer[:toplayers], anngraph)
            if ct == 0: 
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            else:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            # toplayers = int(np.ceil(growcoeff*len(largedifflayer)))

            if current_accuracy < best_accuracy - min_difference: # for loss, use less than
                best_accuracy = current_accuracy
                # save the model to file as dict
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task0')
                no_improvement_count = 0
            elif current_accuracy <= best_accuracy: # less than or equal to encourage generalization
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task0')
                no_improvement_count += 1
            else:
                # print("growth shows no improvement, attempting another grown and prune process.")
                # model, anngraph, graphnameslist, duplicatenode, frozen_layers, regfactor = load_data(task_prefix='task'+str(tasknum), num_outputs=num_outputs)
                # gonext = True
                # break
                no_improvement_count += 1

            # print time in minutes
            end_time = time.time()
            print(f"Arch {ct} took {end_time - start_time} seconds")
        else:
            print(f"Growth stopping at epoch {ct}")
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            break

    # load data
    # if gonext:
    #     gonext = False # reset flag
    #     continue

    dynamic_stop_lr_index = dynamic_stop_lr_index_orig
    model, anngraph, graphnameslist, duplicatenode, frozen_layers= load_data(task_prefix='task0', num_outputs=num_outputs)
    stop_inaccuracy = best_accuracy+acc_drop_frac-best_accuracy*acc_drop_frac
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    # print("descending")
    # model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=False, graphnameslist=graphnameslist)
    print("start of io pruning")
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, allow_io_deletes = True, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    current_accuracy = min(best_accuracy, stop_inaccuracy)
    # TODO: update the best_accuracy value?
    # print the number of layers after pruning
    print(f"Number of layers is {len(anngraph.keys())} after pruning.")
    print(f"End of grown and prune process of iteration {cta} of task {tasknum}")

for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    frozen_layers.append(layername)

anngraph = set_deletable_false(anngraph)

# build param_group
# since it is just task 0, we'll just append the graphnameslist
graphnameslist.append([])
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    graphnameslist[-1].append(layername)

anngraph = add_through_network(model, duplicatenode, anngraph)


# %%

tasknum = 1
best_accuracy = 1e6 # large number if loss is used
no_improvement_count = 0
current_accuracy = 1
stop_inaccuracy = 1.0
datasets_train_buf, class_weights_train, ignore_indices_train = task_aware_reservoir_update(datasets_train_buf, datasets_train[tasknum], task_id=tasknum, memory_size=memory_size)
datasets_val_buf, class_weights_val, ignore_indices_val = task_aware_reservoir_update(datasets_val_buf, datasets_val[tasknum], task_id=tasknum, memory_size=memory_size)
for cta in range(growpruneiter):
    if cta > 0:
        anngraph = add_through_network(model, duplicatenode, anngraph)
    no_improvement_count = 0
    for ct in range(max_training_iters):
        start_time = time.time()
        if patience > no_improvement_count:
            anngraph_new_layer_no = len(anngraph.keys())
            print(f"Arch Current inacc: {current_accuracy}")
            # update the parame ter group
            
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            model, largedifflayer = calculate_layer_output_difference(model, datasets_train_buf, datasets_val_buf, regcoeff=regcoeff, class_weights=class_weights_train, ignore_indices=ignore_indices_train)
            # toplayers = int(np.ceil(growcoeff*len(largedifflayer)))

            print(f"Layers with the largest difference: {largedifflayer[:toplayers]}")
            anngraph = grow_network(model, datasets_train_buf, largedifflayer[:toplayers], anngraph)
            if ct == 0:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            else:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)

            if current_accuracy < best_accuracy - min_difference: # for loss, use less than
                best_accuracy = current_accuracy
                # save the model to file as dict
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count = 0
            elif current_accuracy <= best_accuracy: # less than or equal to encourage generalization
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count += 1
            else:
                # print("growth shows no improvement, attempting another grown and prune process.")
                # model, anngraph, graphnameslist, duplicatenode, frozen_layers, regfactor = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
                # gonext = True
                # break
                no_improvement_count += 1

            end_time = time.time()

            print(f"Arch {ct} took {end_time - start_time} seconds")
        else:
            print(f"Growth stopping at epoch {ct}")
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            break
    print(f"Start of iterative pruning")
    # load data
    dynamic_stop_lr_index = dynamic_stop_lr_index_orig
    model, anngraph, graphnameslist, duplicatenode, frozen_layers = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
    stop_inaccuracy = best_accuracy+acc_drop_frac-best_accuracy*acc_drop_frac
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    # print("descending")
    # model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=False, graphnameslist=graphnameslist)
    print("start of io pruning")
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, allow_io_deletes = True, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    current_accuracy = min(best_accuracy, stop_inaccuracy)
    # TODO: update the best_accuracy value?
    # print the number of layers after pruning
    print(f"Number of layers is {len(anngraph.keys())} after pruning.")
    print(f"End of grown and prune process of iteration {cta} of task {tasknum}")

# %%
frozen_layers = []
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    frozen_layers.append(layername)

prevgraphnameslist = list(chain.from_iterable(graphnameslist))
graphnameslist.append([])
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    if layername not in prevgraphnameslist:
        graphnameslist[-1].append(layername)

anngraph = set_deletable_false(anngraph)

anngraph = add_through_network(model, duplicatenode, anngraph)


# %%
best_accuracy = 1e6 # large number if loss is used
current_accuracy = 1
stop_inaccuracy = 1.0
tasknum = 2
datasets_train_buf, class_weights_train, ignore_indices_train = task_aware_reservoir_update(datasets_train_buf, datasets_train[tasknum], task_id=tasknum, memory_size=memory_size)
datasets_val_buf, class_weights_val, ignore_indices_val = task_aware_reservoir_update(datasets_val_buf, datasets_val[tasknum], task_id=tasknum, memory_size=memory_size)
# datasets_train_buf, datasets_val_buf = datasets_train[tasknum], datasets_val[tasknum]
for cta in range(growpruneiter):
    if cta > 0:
        anngraph = add_through_network(model, duplicatenode, anngraph)
    no_improvement_count = 0
    for ct in range(max_training_iters):
        start_time = time.time()
        if patience > no_improvement_count:
            anngraph_new_layer_no = len(anngraph.keys())
            print(f"Arch Current inacc: {current_accuracy}")
            # update the parame ter group
            
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            model, largedifflayer = calculate_layer_output_difference(model, datasets_train_buf, datasets_val_buf, regcoeff=regcoeff, class_weights=class_weights_train, ignore_indices=ignore_indices_train)
            # toplayers = int(np.ceil(growcoeff*len(largedifflayer)))

            print(f"Layers with the largest difference: {largedifflayer[:toplayers]}")
            anngraph = grow_network(model, datasets_train_buf, largedifflayer[:toplayers], anngraph)
            if ct == 0: # do not freeze layers
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            else:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)   

            if current_accuracy < best_accuracy - min_difference: # for loss, use less than
                best_accuracy = current_accuracy
                # save the model to file as dict
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count = 0
            elif current_accuracy <= best_accuracy: # less than or equal to encourage generalization
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count += 1
            else:
                # print("growth shows no improvement, attempting another grown and prune process.")
                # model, anngraph, graphnameslist, duplicatenode, frozen_layers, regfactor = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
                # gonext = True
                # break
                no_improvement_count += 1

            end_time = time.time()

            print(f"Arch {ct} took {end_time - start_time} seconds")
        else:
            print(f"Growth stopping at epoch {ct}")
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            break
    print(f"Start of iterative pruning")
    # load data
    dynamic_stop_lr_index = dynamic_stop_lr_index_orig
    model, anngraph, graphnameslist, duplicatenode, frozen_layers = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
    stop_inaccuracy = best_accuracy+acc_drop_frac-best_accuracy*acc_drop_frac
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    # print("descending")
    # model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=False, graphnameslist=graphnameslist)
    print("start of io pruning")
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, allow_io_deletes = True, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    current_accuracy = min(best_accuracy, stop_inaccuracy)
    # TODO: update the best_accuracy value?
    # print the number of layers after pruning
    print(f"Number of layers is {len(anngraph.keys())} after pruning.")
    print(f"End of grown and prune process of iteration {cta} of task {tasknum}")

# %%
frozen_layers = []
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    frozen_layers.append(layername)

prevgraphnameslist = list(chain.from_iterable(graphnameslist))
graphnameslist.append([])
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    if layername not in prevgraphnameslist:
        graphnameslist[-1].append(layername)

anngraph = set_deletable_false(anngraph)

anngraph = add_through_network(model, duplicatenode, anngraph)


# %%
best_accuracy = 1e6 # large number if loss is used
current_accuracy = 1
stop_inaccuracy = 1.0
tasknum = 3
datasets_train_buf, class_weights_train, ignore_indices_train = task_aware_reservoir_update(datasets_train_buf, datasets_train[tasknum], task_id=tasknum, memory_size=memory_size)
datasets_val_buf, class_weights_val, ignore_indices_val = task_aware_reservoir_update(datasets_val_buf, datasets_val[tasknum], task_id=tasknum, memory_size=memory_size)

for cta in range(growpruneiter):
    if cta > 0:
        anngraph = add_through_network(model, duplicatenode, anngraph)
    no_improvement_count = 0
    for ct in range(max_training_iters):
        start_time = time.time()
        if patience > no_improvement_count:
            anngraph_new_layer_no = len(anngraph.keys())
            print(f"Arch Current inacc: {current_accuracy}")
            # update the parame ter group
            
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            model, largedifflayer = calculate_layer_output_difference(model, datasets_train_buf, datasets_val_buf, regcoeff=regcoeff, class_weights=class_weights_train, ignore_indices=ignore_indices_train)
            # toplayers = int(np.ceil(growcoeff*len(largedifflayer)))

            print(f"Layers with the largest difference: {largedifflayer[:toplayers]}")
            anngraph = grow_network(model, datasets_train_buf, largedifflayer[:toplayers], anngraph)
            if ct == 0: # do not freeze layers
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            else:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)   

            if current_accuracy < best_accuracy - min_difference: # for loss, use less than
                best_accuracy = current_accuracy
                # save the model to file as dict
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count = 0
            elif current_accuracy <= best_accuracy: # less than or equal to encourage generalization
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count += 1
            else:
                # print("growth shows no improvement, attempting another grown and prune process.")
                # model, anngraph, graphnameslist, duplicatenode, frozen_layers, regfactor = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
                # gonext = True
                # break
                no_improvement_count += 1

            end_time = time.time()

            print(f"Arch {ct} took {end_time - start_time} seconds")
        else:
            print(f"Growth stopping at epoch {ct}")
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            break
    print(f"Start of iterative pruning")
    # load data
    dynamic_stop_lr_index = dynamic_stop_lr_index_orig
    model, anngraph, graphnameslist, duplicatenode, frozen_layers = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
    stop_inaccuracy = best_accuracy+acc_drop_frac-best_accuracy*acc_drop_frac
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    # print("descending")
    # model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=False, graphnameslist=graphnameslist)
    print("start of io pruning")
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, allow_io_deletes = True, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    current_accuracy = min(best_accuracy, stop_inaccuracy)
    # TODO: update the best_accuracy value?
    # print the number of layers after pruning
    print(f"Number of layers is {len(anngraph.keys())} after pruning.")
    print(f"End of grown and prune process of iteration {cta} of task {tasknum}")

# %%
frozen_layers = []
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    frozen_layers.append(layername)

prevgraphnameslist = list(chain.from_iterable(graphnameslist))
graphnameslist.append([])
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    if layername not in prevgraphnameslist:
        graphnameslist[-1].append(layername)

anngraph = set_deletable_false(anngraph)

anngraph = add_through_network(model, duplicatenode, anngraph)


# %%
best_accuracy = 1e6 # large number if loss is used
current_accuracy = 1
stop_inaccuracy = 1.0
tasknum = 4
datasets_train_buf, class_weights_train, ignore_indices_train = task_aware_reservoir_update(datasets_train_buf, datasets_train[tasknum], task_id=tasknum, memory_size=memory_size)
datasets_val_buf, class_weights_val, ignore_indices_val = task_aware_reservoir_update(datasets_val_buf, datasets_val[tasknum], task_id=tasknum, memory_size=memory_size)
# datasets_train_buf, datasets_val_buf = datasets_train[tasknum], datasets_val[tasknum]
for cta in range(growpruneiter):
    if cta > 0:
        anngraph = add_through_network(model, duplicatenode, anngraph)
    no_improvement_count = 0
    for ct in range(max_training_iters):
        start_time = time.time()
        if patience > no_improvement_count:
            anngraph_new_layer_no = len(anngraph.keys())
            print(f"Arch Current inacc: {current_accuracy}")
            # update the parame ter group
            
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            model, largedifflayer = calculate_layer_output_difference(model, datasets_train_buf, datasets_val_buf, regcoeff=regcoeff, class_weights=class_weights_train, ignore_indices=ignore_indices_train)
            # toplayers = int(np.ceil(growcoeff*len(largedifflayer)))

            print(f"Layers with the largest difference: {largedifflayer[:toplayers]}")
            anngraph = grow_network(model, datasets_train_buf, largedifflayer[:toplayers], anngraph)
            if ct == 0: # do not freeze layers
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)
            else:
                current_accuracy = train_network(model, datasets_train_buf, datasets_val_buf, class_weights_train, num_epochs=num_epochs, stop_lr=1e-5, lamb=0, regcoeff=regcoeff, device='cpu', freeze_prev_layers=False, graphnameslist=graphnameslist, target_accuracy=max(0.6, 1-stop_inaccuracy), ignore_indices=ignore_indices_train)   

            if current_accuracy < best_accuracy - min_difference: # for loss, use less than
                best_accuracy = current_accuracy
                # save the model to file as dict
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count = 0
            elif current_accuracy <= best_accuracy: # less than or equal to encourage generalization
                save_data(model, anngraph, duplicatenode, graphnameslist, frozen_layers, task_prefix='task{}'.format(tasknum))
                no_improvement_count += 1
            else:
                # print("growth shows no improvement, attempting another grown and prune process.")
                # model, anngraph, graphnameslist, duplicatenode, frozen_layers, regfactor = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
                # gonext = True
                # break
                no_improvement_count += 1

            end_time = time.time()

            print(f"Arch {ct} took {end_time - start_time} seconds")
        else:
            print(f"Growth stopping at epoch {ct}")
            calculate_overall_accuracy(model, total_dataset_val, device='cpu')
            break
    print(f"Start of iterative pruning")
    # load data
    dynamic_stop_lr_index = dynamic_stop_lr_index_orig
    model, anngraph, graphnameslist, duplicatenode, frozen_layers = load_data(task_prefix='task{}'.format(tasknum), num_outputs=num_outputs)
    stop_inaccuracy = best_accuracy+acc_drop_frac-best_accuracy*acc_drop_frac
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    # print("descending")
    # model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=False, graphnameslist=graphnameslist)
    print("start of io pruning")
    model, anngraph, graphnameslist, duplicatenode, frozen_layers, stop_inaccuracy = prune_model_iter(model, anngraph, duplicatenode, tasknum, stop_inaccuracy, num_outputs, in_nodes=in_nodes, out_nodes=out_nodes, class_weights=class_weights_train, ascending=True, graphnameslist=graphnameslist, allow_io_deletes = True, disable_sum_bias=True, acc_drop_frac = 0.001, ignore_indices=ignore_indices_train)
    current_accuracy = min(best_accuracy, stop_inaccuracy)
    # TODO: update the best_accuracy value?
    # print the number of layers after pruning
    print(f"Number of layers is {len(anngraph.keys())} after pruning.")
    print(f"End of grown and prune process of iteration {cta} of task {tasknum}")


# %%

def get_total_param(graphnameslist):
    """
    Compute the overall mean of the sub-list sums extracted from graphnameslist.
    
    For each sub-list in graphnameslist:
      - For each string element:
          a. If the string contains "linear", assign the value 1.
          b. Otherwise, split the string on '_' and convert the last segment into a float.
      - Compute the mean of these values.
      
    Finally, return the mean of these sub-list sums.
    """
    sublist_means = []  # List to store the mean value from each sub-list

    # Process each sub-list in the provided graphnameslist
    for sublist in graphnameslist:
        values = []  # List to store the numbers extracted from each string in the sub-list
        for element in sublist:
            if "linear" in element:
                # If the string contains "linear", we use 1 as its value.
                num = 1
            else:
                # Otherwise, split the string by '_' and take the last segment as the number.
                parts = element.split('_')
                try:
                    num = float(parts[-1])
                except ValueError:
                    # In case the last part is not a valid number, default to 0.
                    num = 0
            values.append(num)
        
        # Compute the mean for the current sub-list if it contains elements
        if values:
            sublist_mean = sum(values)
            sublist_means.append(sublist_mean)
    
    # Compute the overall mean from the sub-list means
    if sublist_means:
        return sum(sublist_means)
    else:
        return 0
# Example usage:
allprune = []
for layername in anngraph.keys():
    if 'input' in layername or 'sum' in layername or 'output' in layername or 'identity' in layername: #TODO: does the softmax layer need to be partially frozen?
        continue
    else: 
        allprune.append(layername)

# get the set intersection between allprune and frozen_layers
current_layers = list(set(allprune) - set(frozen_layers))
curlayerno = get_total_param([current_layers]) + get_total_param(graphnameslist)
print(f"Current layer number is {curlayerno}")

save_confusion_matrix(model, total_dataset_val, 
                     class_names=['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
                     device='cpu', 
                     filename='kan_gp_uci_dataset_exemplar_confusion_matrix.png')

print("Computing Final overall accuracy:")
calculate_overall_accuracy(model, total_dataset_val, device='cpu')

logfile.close()