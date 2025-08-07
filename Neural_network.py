import torch
import torch.nn as nn

# 选择设备：优先 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#一共四部分：

#输入 input_encoding，对输入的文本序列进行编码:
class Input_Encoding(nn.Module):
    def __init__(self, len_feature, len_hidden, len_words, longest,
                 weight=None, layer=1, batch_first=True, drop_out=0.3):
        super(Input_Encoding, self).__init__()
        self.len_feature = len_feature  # 输入特征维度
        self.len_hidden = len_hidden    # LSTM 的隐藏层大小
        self.len_words = len_words
        self.longest = longest
        self.layer = layer
        self.dropout = nn.Dropout(drop_out)  # 防止过拟合

        # 在 CPU 上初始化 embedding，然后后面整体搬到 device
        self.embedding = nn.Embedding(num_embeddings=len_words, embedding_dim=len_feature)
        if weight is None:
            x = torch.empty(len_words, len_feature)
            nn.init.xavier_normal_(x)
            self.embedding.weight.data.copy_(x)
        else:
            w = torch.tensor(weight, dtype=torch.float)
            self.embedding.weight.data.copy_(w)

        self.lstm = nn.LSTM(
            input_size=len_feature,
            hidden_size=len_hidden,
            num_layers=layer,
            batch_first=batch_first,
            bidirectional=True
        )

    def forward(self, x):
        # 确保输入为 LongTensor 并搬到 device
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.long, device=device)
        else:
            x = x.long().to(device)

        x = self.embedding(x)
        x = self.dropout(x)
        self.lstm.flatten_parameters()  # 把 LSTM 的权重在内存里整理成一块连续区域，提高运算性能
        x, _ = self.lstm(x)  # 每个时间步隐藏状态  [batch_size, seq_len, 2*hidden_dim]
        return x


#差异性计算
class Local_Inference_Modeling(nn.Module):
    def __init__(self):
        super(Local_Inference_Modeling, self).__init__()
        self.softmax1 = nn.Softmax(dim=1)
        self.softmax2 = nn.Softmax(dim=2)

    def forward(self, x, y):  # [B, LX, D] [B, LY, D]
        x = x.to(device)
        y = y.to(device)

        e = torch.matmul(x, y.transpose(1, 2))  # [B, LX, LY]
        ex = self.softmax2(e)
        ex = ex.bmm(y)  # bmm 是固定三维张量相乘
        ey = self.softmax1(e)
        ey = ey.transpose(1, 2).bmm(x)
        mx = torch.cat([x, ex, x - ex, x * ex], dim=-1)
        my = torch.cat([y, ey, y - ey, y * ey], dim=-1)
        return mx, my


#组合推理
class Inference_Modeling(nn.Module):
    def __init__(self, len_feature, len_hidden_m, len_hidden, layer=1, batch_first=True, drop_out=0.3):
        super(Inference_Modeling, self).__init__()
        self.linear = nn.Linear(len_hidden_m, len_feature)
        self.lstm = nn.LSTM(
            input_size=len_feature,
            hidden_size=len_hidden,
            num_layers=layer,
            batch_first=batch_first,
            bidirectional=True
        )
        self.dropout = nn.Dropout(drop_out)

    def forward(self, x):
        x = x.to(device)
        x = self.linear(x)
        x = self.dropout(x)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        return x


#预测
class Prediction(nn.Module):
    def __init__(self, len_v, len_mid, type_num=4, drop_out=0.3):
        super(Prediction, self).__init__()
        # mlp 多层感知机
        self.mlp = nn.Sequential(
            nn.Dropout(drop_out),
            nn.Linear(len_v, len_mid),
            nn.Tanh(),
            nn.Linear(len_mid, type_num)
        )

    def forward(self, a, b):
        a = a.to(device)
        b = b.to(device)
        v_a_avg = a.mean(dim=1)
        v_a_max = a.max(dim=1)[0]
        v_b_avg = b.mean(dim=1)
        v_b_max = b.max(dim=1)[0]
        x = torch.cat((v_a_avg, v_a_max, v_b_avg, v_b_max), dim=-1)
        return self.mlp(x)


class ESIM(nn.Module):
    def __init__(self, len_feature, len_hidden, len_words, longest, type_num=4,
                 weight=None, layer=1, batch_first=True, drop_out=0.3):
        super(ESIM, self).__init__()
        self.len_words = len_words
        self.longest = longest

        self.input_encoding = Input_Encoding(
            len_feature, len_hidden, len_words, longest,
            weight=weight, layer=layer, batch_first=batch_first, drop_out=drop_out
        )
        self.local_inference_model = Local_Inference_Modeling()
        self.inference_model = Inference_Modeling(
            len_feature, len_hidden * 8, len_hidden,
            layer=layer, batch_first=batch_first, drop_out=drop_out
        )
        self.prediction = Prediction(8 * len_hidden, len_hidden, type_num, drop_out=drop_out)

        # 将整体模型搬到 device
        self.to(device)

    def forward(self, x, y):
        x = self.input_encoding(x)
        y = self.input_encoding(y)
        mx, my = self.local_inference_model(x, y)
        vx = self.inference_model(mx)
        vy = self.inference_model(my)
        output = self.prediction(vx, vy)
        return output
