import random as rd
import os,csv
from prework import Random_embedding,Glove_embedding
from comparison import plot

file_path=os.path.join('snli_1.0','snli_1.0_train.txt')
with open(file_path,'r') as f:
    train_tsv=csv.reader(f,delimiter='\t')
    tmp=list(train_tsv)
train=tmp[1:]


file_path=os.path.join('..','task2','glove.6B','glove.6B.50d.txt')
with open(file_path,'rb') as f:
    lines = f.readlines()

trained_dict=dict()
n=len(lines)

for i in range(n):
    line=lines[i].split()
    trained_dict[line[0].upper()]=[float(line[j]) for j in range(1,51)]

file_path=os.path.join('snli_1.0','snli_1.0_test.txt')
with open(file_path,'r') as f:
    test_tsv=csv.reader(f,delimiter='\t')
    test=list(test_tsv)
test=test[1:]

rd.seed(2025)
data=train+test
epoch=50
len_feature=50
len_hidden=50
batch_size=1000
lr=0.001

rd.seed(2025)
random_embedding=Random_embedding(data1=train,data2=test)
random_embedding.get_id()

rd.seed(2025)
glove_embedding=Glove_embedding(data1=train,data2=test,trained_dict=trained_dict)
glove_embedding.get_id()

plot(random_embedding,glove_embedding,len_feature,len_hidden,lr,batch_size,epoch)










