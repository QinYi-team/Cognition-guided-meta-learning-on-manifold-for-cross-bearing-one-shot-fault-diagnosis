import torch
import numpy as np
import learn2learn as l2l
import visdom
import os
from model import Net4CNN
from data import *
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
import random
import torch.nn.functional as F
import torch.nn.init as init
import scipy
import math
from sklearn.manifold import TSNE
from matplotlib.colors import ListedColormap
import pandas as pd
import seaborn as sns
torch.manual_seed(2)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class CGML_Model(object):
    def __init__(self, ways, shots):
        self.model = Net4CNN(1).to(device) 
        self.ways = ways
        self.shots = shots
        self.losses = []
        self.accuracies = []

        # Please adjust the hyperparameters
        self.inner_loss = 0.1
        self.outer_loss = 0.0001
        self.CAF_lr = 0.1
        self.Epochs = 1
        self.meta_batch_size = 30
        self.adaptation_steps = 16

        self.CAF_raw = torch.nn.Parameter(torch.tensor((1 / (1 + self.shots)), device=device), requires_grad=True)
        dim = 24
        CP = torch.randn(ways, dim, device=device, requires_grad=True)
        self.CP = torch.nn.Parameter(CP)
    @property
    def CAF(self):
        return torch.clamp(torch.relu(self.CAF_raw), min=1e-6)

    def build_tasks(self, mode, ways, shots, num_tasks, filter_labels):
        dataset = l2l.data.MetaDataset(Meta_Dataset(mode=mode))
        new_ways = len(filter_labels) if filter_labels is not None else ways
        assert shots * 2 * new_ways <= dataset.__len__() // ways * new_ways, "Reduce the number of shots!"
        tasks = l2l.data.TaskDataset(dataset, task_transforms=[
            l2l.data.transforms.FusedNWaysKShots(dataset, new_ways, 2 * shots, filter_labels=filter_labels),
            l2l.data.transforms.LoadData(dataset),
            l2l.data.transforms.RemapLabels(dataset, shuffle=True),
            l2l.data.transforms.ConsecutiveLabels(dataset),
        ], num_tasks=num_tasks)
        return tasks

    def fast_adapt(self, batch, learner, loss, adaptation_steps, shots, ways):
        data, labels = batch
        data, labels = data.to(device), labels.to(device)
        sort = torch.sort(labels)
        data = data.squeeze(0)[sort.indices].squeeze(0)
        labels = labels.squeeze(0)[sort.indices].squeeze(0)
        query_num = shots
        support_indices = np.zeros(data.size(0), dtype=bool)
        selection = np.arange(ways) * (shots + query_num)
        for offset in range(shots):
            support_indices[selection + offset] = True
        query_indices = torch.from_numpy(~support_indices)
        support_indices = torch.from_numpy(support_indices)
        support_data = data[support_indices]
        query_data = data[query_indices]
        support_labels = labels[support_indices].long()
        query_labels = labels[query_indices].long()
        for step in range(adaptation_steps):
            support_embeddings = learner(support_data)
            loss_adapt = 0
            for i, mean in enumerate(self.CP):
                selected_embeddings = support_embeddings[support_labels == i]
                for vector in selected_embeddings:
                    processed_value = self.grassmannian_distance(vector, mean)
                    processed_value = F.relu(processed_value - self.CAF.to(device)) ** 2
                    loss_adapt += processed_value
            learner.adapt(loss_adapt)
        query_embeddings = learner(query_data)
        logits = []
        for query in query_embeddings:
            distances = []
            for class_mean in self.CP:
                distance = self.grassmannian_distance(query, class_mean)
                distances.append(distance)
            logits.append(torch.stack(distances))
        logits = torch.stack(logits).neg()
        logits = logits.to(device)
        loss_classification = loss(logits, query_labels)
        acc = accuracy(logits, query_labels)
        loss_inter = sum(
            F.relu(
                (2 * self.CAF.to(device) - self.grassmannian_distance(self.CP[i], self.CP[j]))
            ) ** 2
            for i in range(ways) for j in range(i + 1, ways)
            )
        loss = loss_classification + 0.1 * loss_inter

        return loss, acc

    def grassmannian_distance(self, a1, a2):
        a1 = a1.view(-1, 1)
        a2 = a2.view(-1, 1)
        P_a1 = (a1 @ a1.T) / torch.norm(a1)**2  
        P_a2 = (a2 @ a2.T) / torch.norm(a2)**2  
        diff = P_a1 - P_a2
        distance = (2**(-0.5)) * torch.norm(diff, p='fro')
        return distance

    def train(self):
        shots = self.shots
        meta_lr = self.outer_loss
        fast_lr = self.inner_loss
        CAF_raw_lr = self.CAF_lr
        model = l2l.algorithms.MAML(self.model, lr=fast_lr)
        optimizer = torch.optim.Adam([
            {'params': model.parameters()},
            {'params': self.CP},
            {'params': self.CAF_raw, 'lr': CAF_raw_lr}  # 单独设置学习率
        ], lr=meta_lr)
        loss = torch.nn.CrossEntropyLoss(reduction='mean')
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.1, patience=2, verbose=True)
        train_ways = valid_ways = self.ways
        print(f"{train_ways}-ways, {shots}-shots for training ...")
        train_tasks = self.build_tasks('train', train_ways, shots, 1000, None)
        valid_tasks = self.build_tasks('validation', valid_ways, shots, 200, None)
        Epochs = self.Epochs
        meta_batch_size = self.meta_batch_size
        adaptation_steps = self.adaptation_steps
        for ep in range(Epochs):
            meta_train_error = 0.0
            meta_train_accuracy = 0.0
            meta_valid_error = 0.0
            meta_valid_accuracy = 0.0
            optimizer.zero_grad()
            for i in range(meta_batch_size):
                learner = model.clone()
                task = train_tasks.sample()
                evaluation_error, evaluation_accuracy = self.fast_adapt(task, learner, loss, adaptation_steps, shots, train_ways)
                evaluation_error.backward()
                meta_train_error += evaluation_error.item()
                meta_train_accuracy += evaluation_accuracy.item()
            optimizer.step()
            for task in valid_tasks:
                learner = model.clone()
                evaluation_error, evaluation_accuracy = self.fast_adapt(task, learner, loss, adaptation_steps, shots, valid_ways)
                meta_valid_error += evaluation_error.item()
                meta_valid_accuracy += evaluation_accuracy.item()
            lr_scheduler.step(meta_valid_accuracy)
            print(self.CAF)  
            print('Iteration', ep+1)
            print(f'Meta Train Error: {meta_train_error / meta_batch_size: .4f}')
            print(f'Meta Train Accuracy: {meta_train_accuracy / meta_batch_size: .4f}')
            print(f'Meta Valid Error: {meta_valid_error / len(valid_tasks): .4f}')
            print(f'Meta Valid Accuracy: {meta_valid_accuracy / len(valid_tasks): .4f}')
            print('\n')

Model = CGML_Model(ways=4, shots=1) 
Model.train() 