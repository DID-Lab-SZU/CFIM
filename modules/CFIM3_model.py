import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from modules.layers import FactorizationMachine, MultiLayerPerceptron, FeatureEmbedding, FeatureEmbedding_Frozen
import modules.layers as layer

class LehmerFusionLayer(nn.Module):
    def __init__(self, init_p=2.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(init_p)))
        
    def forward(self, dm: torch.Tensor, tm: torch.Tensor):
        p = self.p
        lse_num = torch.logaddexp((p + 1.0) * dm, (p + 1.0) * tm)
        lse_den = torch.logaddexp(p * dm, p * tm)
        output = lse_num - lse_den
        return output

class MaskedNet(nn.Module):
    def __init__(self, opt):
        super(MaskedNet, self).__init__()
        self.latent_dim = opt["latent_dim"]
        self.feature_num = opt["feat_num"]
        self.field_num = opt["field_num"]
        self.task_num = opt['task_num']
        self.domain_num = len(opt['domain_list'])
        self.embed_dims = opt["mlp_dims"]
        self.dropout = opt["mlp_dropout"]
        self.use_bn = opt["use_bn"]
        self.p = opt["p"]
        self.ticket = False
        self.temp = 1
        self.dnn_dim = self.field_num * self.latent_dim
        self.embedding = FeatureEmbedding(self.feature_num, self.latent_dim)
        
    def init_masknet(self):
        self.domain_hypernet = MultiLayerPerceptron(self.dnn_dim, self.embed_dims, output_layer=False, dropout=self.dropout, use_bn=self.use_bn)
        self.task_hypernet = MultiLayerPerceptron(self.dnn_dim, self.embed_dims, output_layer=False, dropout=self.dropout, use_bn=self.use_bn)
        self.domain_task_embedding = FeatureEmbedding_Frozen(self.feature_num, self.latent_dim)
        self.domain1_mask = torch.nn.Linear(self.embed_dims[-1], self.field_num)
        self.domain2_mask = torch.nn.Linear(self.embed_dims[-1], self.field_num)
        self.domain3_mask = torch.nn.Linear(self.embed_dims[-1], self.field_num)
        self.task1_mask = torch.nn.Linear(self.embed_dims[-1], self.field_num)
        self.task2_mask = torch.nn.Linear(self.embed_dims[-1], self.field_num)
        self.domain_fuse_F = LehmerFusionLayer(init_p=self.p)
        for layer in [self.domain1_mask, self.domain2_mask, self.domain3_mask,
                      self.task1_mask, self.task2_mask]:
            nn.init.constant_(layer.bias, 1.0)

    def compute_mask(self, embed):
        x_dnn = embed.view(-1, self.dnn_dim)
        domain_hyper_outpot = self.domain_hypernet(x_dnn)
        task_hypernet_outpot = self.task_hypernet(x_dnn)
        dm1 = self.domain1_mask(domain_hyper_outpot)
        dm2 = self.domain2_mask(domain_hyper_outpot)
        dm3 = self.domain3_mask(domain_hyper_outpot)
        tm1 = self.task1_mask(task_hypernet_outpot)
        tm2 = self.task2_mask(task_hypernet_outpot)
        dtmask1 = self.domain_fuse_F(dm1,tm1)
        dtmask2 = self.domain_fuse_F(dm1,tm2)
        dtmask3 = self.domain_fuse_F(dm2,tm1)
        dtmask4 = self.domain_fuse_F(dm2,tm2)
        dtmask5 = self.domain_fuse_F(dm3,tm1)
        dtmask6 = self.domain_fuse_F(dm3,tm2)
        if self.ticket:
            dtmask1 = (dtmask1 > 0).float()
            dtmask2 = (dtmask2 > 0).float()
            dtmask3 = (dtmask3 > 0).float()
            dtmask4 = (dtmask4 > 0).float()
            dtmask5 = (dtmask5 > 0).float()
            dtmask6 = (dtmask6 > 0).float()
        else:
            dtmask1 = torch.sigmoid(self.temp * dtmask1)
            dtmask2 = torch.sigmoid(self.temp * dtmask2)
            dtmask3 = torch.sigmoid(self.temp * dtmask3)
            dtmask4 = torch.sigmoid(self.temp * dtmask4)
            dtmask5 = torch.sigmoid(self.temp * dtmask5)
            dtmask6 = torch.sigmoid(self.temp * dtmask6)
            self.dtmask_s1 = dtmask1
            self.dtmask_s2 = dtmask2
            self.dtmask_s3 = dtmask3
            self.dtmask_s4 = dtmask4
            self.dtmask_s5 = dtmask5
            self.dtmask_s6 = dtmask6

        return dtmask1, dtmask2, dtmask3, dtmask4, dtmask5, dtmask6

    def mask_embedding(self, x):
        embed = self.embedding(x)
        scaling = 1./ sigmoid(1.0)
        
        if self.ticket:
            embed_mask = self.domain_task_embedding(x)
            dtmask1, dtmask2, dtmask3, dtmask4, dtmask5, dtmask6 = self.compute_mask(embed_mask.detach())
        else:
            dtmask1, dtmask2, dtmask3, dtmask4, dtmask5, dtmask6 = self.compute_mask(embed.detach())
        embed11 = embed * scaling * dtmask1.unsqueeze(2)
        embed12 = embed * scaling * dtmask2.unsqueeze(2)
        embed21 = embed * scaling * dtmask3.unsqueeze(2)
        embed22 = embed * scaling * dtmask4.unsqueeze(2)
        embed31 = embed * scaling * dtmask5.unsqueeze(2)
        embed32 = embed * scaling * dtmask6.unsqueeze(2)

        return embed11, embed12, embed21, embed22, embed31, embed32

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, field_num)``

        """
        pass

    def reg1_i(self):
        regloss = (self.dtmask_s1 + self.dtmask_s2)
        return regloss
    
    def reg1_j(self):
        regloss = (self.dtmask_s3 + self.dtmask_s4)
        return regloss
    
    def reg1_k(self):
        regloss = (self.dtmask_s5 + self.dtmask_s6)
        return regloss

class MaskDNN(MaskedNet):
    def __init__(self, opt):
        super(MaskDNN, self).__init__(opt)
        embed_dims = opt["mlp_dims"]
        dropout = opt["mlp_dropout"]
        use_bn = opt["use_bn"]
        self.dnn_dim = self.field_num * self.latent_dim
        self.share_dnn = MultiLayerPerceptron(self.dnn_dim, embed_dims[:1], output_layer=False, dropout=dropout, use_bn=use_bn)
        self.dnn = torch.nn.ModuleList([
            MultiLayerPerceptron(embed_dims[0], embed_dims[1:], dropout, use_bn=use_bn)
            for i in range(self.domain_num * self.task_num)
        ])
        self.init_masknet()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x_embedding = self.mask_embedding(x)
        logit = {}
        for i in range(self.domain_num):
            for j in range(self.task_num):
                x_dnn = x_embedding[2*i+j].view(-1, self.dnn_dim)
                x_dnn = self.dropout(x_dnn)
                x_dnn = self.share_dnn(x_dnn)
                output_dnn = self.dnn[2*i+j](x_dnn)
                logit[2*i+j] = output_dnn
        return logit


class MaskDeepFM(MaskedNet):
    def __init__(self, opt):
        super(MaskDeepFM, self).__init__(opt)
        self.fm = FactorizationMachine(reduce_sum=True)
        embed_dims = opt["mlp_dims"]
        dropout = opt["mlp_dropout"]
        use_bn = opt["use_bn"]
        self.dnn_dim = self.field_num*self.latent_dim
        self.share_dnn = MultiLayerPerceptron(self.dnn_dim, embed_dims[:1], output_layer=False, dropout=dropout, use_bn=use_bn)
        self.dnn = torch.nn.ModuleList([
            MultiLayerPerceptron(embed_dims[0], embed_dims[1:], dropout, use_bn=use_bn)
            for i in range(self.domain_num * self.task_num)
        ])
        self.init_masknet()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x_embedding = self.mask_embedding(x)
        logit = {}
        for i in range(self.domain_num):
            for j in range(self.task_num):
                x_dnn = x_embedding[2*i+j].view(-1, self.dnn_dim)
                x_dnn = self.dropout(x_dnn)
                x_dnn = self.share_dnn(x_dnn)
                output_fm = self.fm(x_embedding[2*i+j])
                output_dnn = self.dnn[2*i+j](x_dnn)
                logit[2*i+j] = output_fm + output_dnn
        return logit


class MaskDeepCross(MaskedNet):
    def __init__(self, opt):
        super(MaskDeepCross, self).__init__(opt)
        self.dnn_dim = self.field_num * self.latent_dim
        cross_num = opt["cross"]
        embed_dims = opt["mlp_dims"]
        dropout = opt["mlp_dropout"]
        use_bn = opt["use_bn"]
        self.share_dnn = MultiLayerPerceptron(self.dnn_dim, embed_dims[:1], output_layer=False, dropout=dropout, use_bn=use_bn)
        self.cross = torch.nn.ModuleList([
            layer.CrossNetwork(embed_dims[0], cross_num) for i in range(self.domain_num * self.task_num)
        ])
        self.dnn = torch.nn.ModuleList([
            MultiLayerPerceptron(embed_dims[0], embed_dims[1:], output_layer=False, dropout=dropout, use_bn=use_bn)
            for i in range(self.domain_num * self.task_num)
        ])
        self.combination = torch.nn.ModuleList([
            torch.nn.Linear(embed_dims[-1] + embed_dims[0], 1, bias=False) for i in
            range(self.domain_num * self.task_num)
        ])
        self.init_masknet()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x_embedding = self.mask_embedding(x)
        logit = {}
        for i in range(self.domain_num):
            for j in range(self.task_num):
                x_dnn = x_embedding[2*i+j].view(-1, self.dnn_dim)
                x_dnn = self.dropout(x_dnn)
                x_dnn = self.share_dnn(x_dnn)
                output_dnn = self.dnn[2*i+j](x_dnn)
                output_cross = self.cross[2*i+j](x_dnn)
                comb_tensor = torch.cat((output_cross, output_dnn), dim=1)
                logit[2*i+j] = self.combination[2*i+j](comb_tensor)
        return logit


def getOptim(network, optim, lr, l2):
    weight_params = map(lambda a: a[1], filter(lambda p: p[1].requires_grad and 'domain' not in p[0] and 'task' not in p[0], network.named_parameters()))
    mask_params = map(lambda a: a[1], filter(lambda p: p[1].requires_grad and ('domain' in p[0] or 'task' in p[0]), network.named_parameters()))

    optim = optim.lower()
    if optim == "sgd":
        return [torch.optim.SGD(weight_params, lr=lr, weight_decay=l2), torch.optim.SGD(mask_params, lr=lr)]
    elif optim == "adam":
        return [torch.optim.Adam(weight_params, lr=lr, weight_decay=l2), torch.optim.Adam(mask_params, lr=lr)]  
    else:
        raise ValueError("Invalid optimizer type: {}".format(optim))


def getModel(model:str, opt):
    model = model.lower()
    if model == "deepfm":
        return MaskDeepFM(opt)
    elif model == "dcn":
        return MaskDeepCross(opt)
    elif model == "dnn":
        return MaskDNN(opt)
    else:
        raise ValueError("Invalid model type: {}".format(model))


def sigmoid(x):
    return float(1./(1.+np.exp(-x)))
