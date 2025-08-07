import numpy as np
import random as rd

import torch
from torch.utils.data import Dataset,DataLoader
from torch.nn.utils.rnn import pad_sequence


def get_train(data):
    train=[]
    for it in data:
        train.append([it[5],it[6],it[0]])
    return train

def get_test(data):
    test=[]
    for it in data:
        test.append([it[5],it[6],it[0]])
    return test

class Random_embedding():
    def __init__(self,data1,data2):
        self.train=get_train(data1)
        self.test=get_test(data2)
        self.data=self.train+self.test
        self.dict_word=dict()
        self.data.sort(key=lambda x:len(x[0].split()))
        self.type={'-':0,'entailment':1,'neutral':2,'contradiction':3}
        self.train_y=[self.type[it[2]] for it in self.train]
        self.test_y=[self.type[it[2]] for it in self.test]
        self.train_matrix1=list()
        self.train_matrix2=list()
        self.test_matrix1=list()
        self.test_matrix2=list()
        self.longest=0
        self.len_words=0

    def get_id(self):
        for it in self.data:
            s=it[0].upper()
            s_split=s.split()
            self.longest=max(self.longest,len(s_split))
            for word in s_split:
                if word not in self.dict_word:
                    self.dict_word[word]=len(self.dict_word)+1
            s = it[1].upper()
            s_split = s.split()
            self.longest=max(self.longest,len(s_split))
            for word in s_split:
                if word not in self.dict_word:
                    self.dict_word[word] = len(self.dict_word) + 1
        self.len_words=len(self.dict_word)+1

        for it in self.train:
            s=it[0].upper()
            s_split=s.split()
            item=[self.dict_word[word] for word in s_split]
            self.train_matrix1.append(item)
            s = it[1].upper()
            s_split = s.split()
            item = [self.dict_word[word] for word in s_split]
            self.train_matrix2.append(item)

        for it in self.test:
            s=it[0].upper()
            s_split=s.split()
            item=[self.dict_word[word] for word in s_split]
            self.test_matrix1.append(item)
            s = it[1].upper()
            s_split = s.split()
            item = [self.dict_word[word] for word in s_split]
            self.test_matrix2.append(item)

class Glove_embedding():
    def __init__(self,data1,data2,trained_dict,test_rate=0.3):
        self.dict_word=dict()
        self.trained_dict=trained_dict
        self.train=get_train(data1)
        self.test=get_test(data2)
        self.data=self.train+self.test
        self.data.sort(key=lambda x: len(x[0].split()))
        self.type = {'-': 0, 'entailment': 1, 'neutral': 2, 'contradiction': 3}
        self.train_y = [self.type[it[2]] for it in self.train]
        self.test_y = [self.type[it[2]] for it in self.test]
        self.train_matrix1 = list()
        self.train_matrix2 = list()
        self.test_matrix1 = list()
        self.test_matrix2 = list()
        self.longest = 0
        self.len_words = 0
        self.embedding=[]

    def get_id(self):
        self.embedding.append([0]*50)
        for it in self.data:
            for i in range(2):
                s=it[i].upper()
                s_split=s.split()
                self.longest=max(self.longest,len(s_split))
                for word in s_split:
                    if word not in self.dict_word:
                        self.dict_word[word]=len(self.dict_word)+1
                        if word in self.trained_dict:
                            self.embedding.append(self.trained_dict[word])
                        else:
                            self.embedding.append([0]*50)
        self.len_words=len(self.dict_word)+1

        for it in self.train:
            s=it[0].upper()
            s_split=s.split()
            item=[self.dict_word[word] for word in s_split]
            self.train_matrix1.append(item)
            s = it[1].upper()
            s_split = s.split()
            item = [self.dict_word[word] for word in s_split]
            self.train_matrix2.append(item)

        for it in self.test:
            s=it[0].upper()
            s_split=s.split()
            item=[self.dict_word[word] for word in s_split]
            self.test_matrix1.append(item)
            s = it[1].upper()
            s_split = s.split()
            item = [self.dict_word[word] for word in s_split]
            self.test_matrix2.append(item)

class ClsDataset(Dataset):
    def __init__(self,s1,s2,rel):
        self.s1=s1
        self.s2=s2
        self.rel=rel

    def __getitem__(self,item):
        return self.s1[item],self.s2[item],self.rel[item]

    def __len__(self):
        return len(self.rel)

def collate_fn(batch_data):
    S1,S2,Rel=zip(*batch_data)
    s1=[torch.LongTensor(it) for it in S1]
    padded_s1=pad_sequence(s1,batch_first=True,padding_value=0)
    s2=[torch.LongTensor(it) for it in S2]
    padded_s2=pad_sequence(s2,batch_first=True,padding_value=0)
    return torch.LongTensor(padded_s1), torch.LongTensor(padded_s2), torch.LongTensor(Rel)

def get_batch(s1,s2,rel,batch_size):
    dataset=ClsDataset(s1,s2,rel)
    dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=False,drop_last=True,collate_fn=collate_fn)
    return dataloader















