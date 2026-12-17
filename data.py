import os
from path import T_CWRU, T_SWJTU
from torch.utils.data import DataLoader, Dataset, Sampler
import random
import numpy as np
from sklearn.preprocessing import normalize
import pandas as pd
import learn2learn as l2l

N_each_class_train = 5
N_each_class_test = 200


def accuracy(predictions, targets):
    # predictions: (n, nc), targets: (n,)
    predictions = predictions.argmax(dim=-1).view(targets.shape)
    return (predictions == targets).sum().float() / targets.shape[0]

def sample_label_shuffle(data, label):
    index = [i for i in range(len(data))]
    np.random.shuffle(index)
    data = data[index]
    label = label[index]
    return data, label
def normalization(x): 
    # method 1:
    # x = x - np.mean(x, axis=1, keepdims=True)
    # x = maxabs_scale(x, axis=1)  # 效果也很好, 2
    # method 2:
    x = normalize(x, norm='l2', axis=1)

    return np.asarray(x)
def get_data_csv(file_dir, num=100000, header=0, shift_step=200, start_position=0):

    data = pd.read_csv(file_dir, header=header, skiprows=range(1, start_position+1)).values.reshape(-1)

    # 当获取到的数据量不足时，继续滚动文件的头部以获取更多数据
    while data.shape[0] < num:
        # print("需要: {}, 从文件 [{}] 获取到的数据量: {}".format(num, file_dir, data.shape[0]))
        # print('我们使用 Shift_step 进行操作: {}\n'.format(shift_step))

        # 增加 header 以滚动文件头部
        header = header + shift_step

        # 从文件读取数据，并将DataFrame转换为一维数组
        data_ = pd.read_csv(file_dir, header=header).values.reshape(-1)

        # 将新获取的数据与之前的数据连接起来
        data = np.concatenate((data, data_), axis=0)

    # 截取总数据量为 num
    data = data[:num]

    # 返回获取到的数据
    return data

class Data:
    def __init__(self):
        self.train = T_CWRU
        self.test = T_SWJTU
        print('T_cross_machine_one_shot')

    def get_data(self, train_mode, n_each_class, sample_len=1024, normalize=True):
        # 获取训练集或测试集文件路径
        data_file = self.train if train_mode else self.test
        # 计算每个类别需要的数据总量
        data_size = n_each_class * sample_len
        # 获取类别的数量（n_way为类别数）
        n_way = len(data_file)  # 类别数
        # 存储处理后的数据集
        data_set = []

        random_number = 10000
        
        # 遍历每个类别
        for i in range(n_way):
            # 从CSV文件中获取数据，指定文件路径、采样数量、表头、数据偏移步长
            if train_mode:
                data = get_data_csv(file_dir=data_file[i], num=data_size, header=0, shift_step=200, start_position=100)  # (N, len)
            else:
                data = get_data_csv(file_dir=data_file[i], num=data_size, header=0, shift_step=200, start_position=data_size + random_number)

            # 将数据reshape为(N, sample_len)的形状
            data = data.reshape(-1, sample_len)
            # 如果需要进行归一化，则调用 normalization 函数
            data = normalization(data) if normalize else data
            # 将处理后的数据添加到数据集中
            data_set.append(data)
        
        # 将数据集沿着新的轴堆叠，形成三维数组 (n_way, n, sample_len)
        data_set = np.stack(data_set, axis=0)
        # 转换数据类型为float32
        data_set = np.asarray(data_set, dtype=np.float32)
        
        # 生成标签，标签的值为0到n_way-1，每个类别有n_each_class个样本
        label = np.arange(n_way, dtype=np.int32).reshape(n_way, 1)
        label = np.repeat(label, n_each_class, axis=1)  # [n_way, examples]

        # print(label)
        
        # 返回处理后的数据集和标签
        return data_set, label  # [Nc, num_each_way, 1, 1024], [Nc, 50]


class Dataset(Dataset):
    def __init__(self, mode):
        self.sample_len = 1024
        self.__getdata__(mode)

    def __getdata__(self, mode):
        if mode == 'train':
            data = Data().get_data(train_mode=True, n_each_class=N_each_class_train,
                                        sample_len=self.sample_len, normalize=True)
            self.x, self.y = data[0], data[1]
        else:
            data = Data().get_data(train_mode=False, n_each_class=N_each_class_test,
                                        sample_len=self.sample_len, normalize=True)
            if mode == 'validation':
                self.x, self.y = data[0], data[1]
                # self.x, self.y = data[0][:, :200], data[1][:, :200]
            elif mode == 'test':
                self.x, self.y = data[0], data[1]

            else:
                exit('Mode error')

        self.x = self.x.reshape([-1, 1, self.sample_len])
        self.y = self.y.reshape(-1)

        # self.x, self.y = sample_label_shuffle(self.x, self.y)
        print(f'x-shape: {self.x.shape}, y-shape: {self.y.shape}')
        # print(self.y)

    def __getitem__(self, item):
        x = self.x[item]
        y = self.y[item]
        return x, y 

    def __len__(self):
        return len(self.x)


class Meta_Dataset(Dataset):
    def __init__(self, mode):
        # super().__init__()
        self.sample_len = 1024
        self.__getdata__(mode)

    def __getdata__(self, mode):
        # 如果模式是 'train'
        if mode == 'train':
            data = Data().get_data(train_mode=True, n_each_class=N_each_class_train,
                                        sample_len=self.sample_len, normalize=True)
            # 将获取到的数据分别赋给 self.x 和 self.y
            self.x, self.y = data[0], data[1]
        # 如果模式不是 'train'，即 'validation' 或 'test'
        else:
            data = Data().get_data(train_mode=False, n_each_class=N_each_class_test,
                                        sample_len=self.sample_len, normalize=True)
            # 根据具体的模式进行数据切片
            if mode == 'validation':
                self.x, self.y = data[0], data[1]
                # self.x, self.y = data[0][:, :200], data[1][:, :200]
            elif mode == 'test':
                self.x, self.y = data[0], data[1]

            else:
                # 如果模式不是 'validation' 或 'test'，则输出错误信息并退出
                exit('Mode error')

        # 调整数据形状，将 x 转换成三维张量 (n_way*n, len, 1)，y 转换成一维数组 (n_way*n)
        self.x = self.x.reshape([-1, 1, self.sample_len])
        self.y = self.y.reshape(-1)

        # 调用 sample_label_shuffle 函数，对样本和标签进行混洗
        self.x, self.y = sample_label_shuffle(self.x, self.y)
        print(f'x-shape: {self.x.shape}, y-shape: {self.y.shape}')

    def __getitem__(self, item):
        x = self.x[item]  # (NC, l)
        y = self.y[item]
        return x, y  # , label 

    def __len__(self):
        return len(self.x)
