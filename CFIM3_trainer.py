import torch
import argparse
import os, sys
from pathlib import Path
import numpy as np
from sklearn import metrics
from utils import trainUtils
from modules import CFIM3_model

parser = argparse.ArgumentParser(description="trainer")
parser.add_argument("--dataset", type=str, help="specify dataset", default="kuairand-pure")
parser.add_argument("--model", type=str, help="specify model", default="dnn")


# training hyperparameters
parser.add_argument("--lr", type=float, help="learning rate", default=1e-4)
parser.add_argument("--l2", type=float, help="L2 regularization", default=3e-5)
parser.add_argument("--bsize", type=int, help="batchsize", default=4096)
parser.add_argument("--optim", type=str, default="Adam", help="optimizer type")
parser.add_argument("--max_epoch", type=int, default=100, help="maxmium epochs")
parser.add_argument("--save_dir", type=Path, default="save/", help="model save directory")

# neural network hyperparameters
parser.add_argument("--dim", type=int, help="embedding dimension", default=16)
parser.add_argument("--mlp_dims", type=int, nargs='+', default=[1024, 512, 256], help="mlp layer size")
parser.add_argument("--mlp_dropout", type=float, default=0.0, help="mlp dropout rate (default:0.0)")
parser.add_argument("--mlp_bn", action="store_true", help="mlp batch normalization")
parser.add_argument("--cross", type=int, help="cross layer", default=3)
parser.add_argument("--domain_list", type=int, default=[0, 1, 2], help="domain_id list")
parser.add_argument("--task_num", type=int, default=2, help="domain_id list")

# device information
parser.add_argument("--cuda", type=int, choices=range(-1, 8), default=5, help="device info")

# mask information
parser.add_argument("--r_lr", type=float, default=1e-4, help="reuse learning rate")
parser.add_argument("--r_l2", type=float, default=3e-7, help="reuse L2 regularization")
parser.add_argument("--mask_weight_init", type=float, default=0.5, help="mask weight initial value")
parser.add_argument("--final_temp", type=float, default=1000, help="final temperature")
parser.add_argument("--init_thre", type=float, default=0.95, help="init threshold")
parser.add_argument("--search_epoch", type=int, default=10, help="search epochs")
parser.add_argument("--rewind_epoch", type=int, default=2, help="rewind epoch")
parser.add_argument("--lambda1", type=float, default=5e-3, help="share loss rate")
parser.add_argument("--p", type=float, default=2.0, help="power exponen")

args = parser.parse_args()

my_seed = 2022
torch.manual_seed(my_seed)
torch.cuda.manual_seed_all(my_seed)
np.random.seed(my_seed)

os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'
os.environ['NUMEXPR_NUM_THREADS'] = '8'
os.environ['NUMEXPR_MAX_THREADS'] = '8'

class Trainer(object):
    def __init__(self, opt):
        self.opt = opt
        self.lr = opt['lr']
        self.l2 = opt['l2']
        self.r_lr = opt['r_lr']
        self.r_l2 = opt['r_l2']
        self.bs = opt['bsize']
        self.model_dir = opt["save_dir"]
        self.model = opt['model']
        self.dataset = opt["dataset"]
        self.domain_list = opt["model_opt"]['domain_list']
        self.task_num = opt["model_opt"]['task_num']
        self.epochs = opt["search_epoch"]
        self.rewind_epoch = opt["rewind_epoch"]
        self.lambda1 = opt["lambda1"]
        
        self.temp_increase = opt["final_temp"] ** (1. / (opt["search_epoch"]-1))
        self.dataloader = trainUtils.getDataLoader(opt["dataset"], opt["data_dir"])
        self.device = trainUtils.getDevice(opt["cuda"])
        self.network = CFIM3_model.getModel(opt["model"], opt["model_opt"]).to(self.device)
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
        self.optim = CFIM3_model.getOptim(self.network, opt["optimizer"],self.lr, self.l2)
        self.logger = trainUtils.get_log(opt['model'])

        self.rewind_model_dir = 'rewind_model'
        self.mask_params_path = 'kuai_mask_params.pth'
        
        self.ds = self.dataloader.get_train_data("train", batch_size=self.bs)
    
    def train_on_batch(self, label1, label2, data, domain, retrain=True):
        self.network.train()
        self.network.zero_grad()
        data, label1, label2, domain = data.to(self.device), label1.to(self.device), label2.to(self.device), domain.to(self.device)
        
        logit = self.network(data)
        logloss11 = self.criterion(logit[0], label1)
        logloss12 = self.criterion(logit[1], label2)
        logloss21 = self.criterion(logit[2], label1)
        logloss22 = self.criterion(logit[3], label2)
        logloss31 = self.criterion(logit[4], label1)
        logloss32 = self.criterion(logit[5], label2)
        
        logloss1 = torch.mean(logloss11 * torch.eq(domain, 0).type(torch.long) + logloss21 * torch.eq(domain, 1).type(
            torch.long) + logloss31 * torch.eq(domain, 2).type(torch.long))
        logloss2 = torch.mean(logloss12 * torch.eq(domain, 0).type(torch.long) + logloss22 * torch.eq(domain, 1).type(
            torch.long) + logloss32 * torch.eq(domain, 2).type(torch.long))
        
        if not retrain:
            regloss = self.lambda1 * torch.mean(self.network.reg1_i() * torch.eq(domain, 0).type(torch.long) + self.network.reg1_j() * torch.eq(domain, 1).type(torch.long) + self.network.reg1_k() * torch.eq(domain, 2).type(torch.long))
            loss = logloss1 + logloss2 + regloss
        else:
            loss = logloss1 + logloss2
            
        loss.backward()
        for optim in self.optim:
            optim.step()
        with torch.no_grad():
            self.network.domain_fuse_F.p.clamp_(min=1e-6)
        return loss.item()

    def eval_on_batch(self, data, domain):
        self.network.eval()
        with torch.no_grad():
            data, domain = data.to(self.device), domain.to(self.device)
            logit = self.network(data)
            logit1 = logit[0] * torch.eq(domain, 0).type(torch.long) + logit[2] * torch.eq(domain, 1).type(torch.long) \
                     + logit[4] * torch.eq(domain, 2).type(torch.long)
            logit2 = logit[1] * torch.eq(domain, 0).type(torch.long) + logit[3] * torch.eq(domain, 1).type(torch.long) \
                     + logit[5] * torch.eq(domain, 2).type(torch.long)
            prob1 = torch.sigmoid(logit1).detach().cpu().numpy()
            prob2 = torch.sigmoid(logit2).detach().cpu().numpy()
        return prob1, prob2
    
    def search(self):
        self.logger.info("ticket:{t}".format(t=self.network.ticket))
        self.logger.info("-----------------Begin Search-----------------")
        for epoch_idx in range(int(self.epochs)):
            train_loss = .0
            step = 0
            if epoch_idx > 0:
                self.network.temp *= self.temp_increase
        
            if epoch_idx == self.rewind_epoch:
                torch.save(self.network.state_dict(), self.rewind_model_dir)
            
            self.logger.info("-----------------Train-----------------")
            for feature, label1, label2, domain in self.ds:
                loss = self.train_on_batch(label1, label2, feature, domain, False)
                train_loss += loss
                step += 1
                if step % 100 == 0:
                    self.logger.info("[Epoch {epoch:d} | Step :{setp:d} | Train Loss:{loss:.6f}".
                                     format(epoch=epoch_idx, setp=step, loss=loss))
            train_loss /= step

            self.logger.info("Temp:{temp:.6f}".format(temp=self.network.temp))
            self.logger.info("-----------------Valuation-----------------")
            val_auc_dict, val_loss_dict = self.evaluate_test("validation")
            val_auc, val_loss = 0, 0
            for d in self.domain_list:
                val_auc += (val_auc_dict[d][1] + val_auc_dict[d][2])
                val_loss += (val_loss_dict[d][1] + val_loss_dict[d][2])
            val_auc = val_auc / 6
            val_loss = val_loss / 6
            self.logger.info(
                "[Epoch {epoch:d} | Train Loss:{loss:.6f} | Val AUC:{val_auc:.6f}, Val Loss:{val_loss:.6f}".
                    format(epoch=epoch_idx, loss=train_loss, val_auc=val_auc, val_loss=val_loss))
                    
        self.logger.info("-----------------Test-----------------")
        te_auc_dict, te_loss_dict = self.evaluate_test("test")
        test_auc, test_loss = 0., 0.
        for d in self.domain_list:
            test_auc += (te_auc_dict[d][1] + te_auc_dict[d][2])
            test_loss += (te_loss_dict[d][1] + te_loss_dict[d][2])
            
            self.logger.info(
                "Final Domain {d:d}| Test T1_AUC: {te_auc_t1:.6f}, Test T1_Loss:{te_loss_t1:.6f}, Test T2_AUC: {te_auc_t2:.6f}, Test T2_Loss:{te_loss_t2:.6f}".
                    format(epoch=epoch_idx, d=d, te_auc_t1=te_auc_dict[d][1], te_loss_t1=te_loss_dict[d][1],
                           te_auc_t2=te_auc_dict[d][2], te_loss_t2=te_loss_dict[d][2]))
        test_auc /= 6
        test_loss /= 6
        self.logger.info("Average AUC:{ave_auc:.6f},Average Loss:{ave_loss:.6f}".format(ave_auc=test_auc, ave_loss=test_loss))
        self.save_mask_params(self.network, self.rewind_epoch)

    def evaluate_test(self, on: str):
        preds_dict = {}
        trues_dict = {}
        for d in self.domain_list:
            preds_dict[d] = {1: [], 2: []}
            trues_dict[d] = {1: [], 2: []}
        for feature, label1, label2, domain in self.dataloader.get_data(on, batch_size=self.bs * 10):
            pred1, pred2 = self.eval_on_batch(feature, domain)
            label1 = label1.detach().cpu().numpy()
            label2 = label2.detach().cpu().numpy()
            domain = domain.detach().cpu().numpy()
            for d in self.domain_list:
                ind = np.nonzero(domain == d)[0]
                preds_dict[d][1].append(pred1[ind])
                trues_dict[d][1].append(label1[ind])
                preds_dict[d][2].append(pred2[ind])
                trues_dict[d][2].append(label2[ind])
        auc_dict = {}
        loss_dict = {}
        for d in self.domain_list:
            auc_dict[d] = {}
            loss_dict[d] = {}
            y_pred1 = np.concatenate(preds_dict[d][1]).astype("float128")
            y_true1 = np.concatenate(trues_dict[d][1]).astype("float128")
            y_pred2 = np.concatenate(preds_dict[d][2]).astype("float128")
            y_true2 = np.concatenate(trues_dict[d][2]).astype("float128")
            auc_dict[d][1] = metrics.roc_auc_score(y_true1, y_pred1)
            loss_dict[d][1] = metrics.log_loss(y_true1, y_pred1)
            auc_dict[d][2] = metrics.roc_auc_score(y_true2, y_pred2)
            loss_dict[d][2] = metrics.log_loss(y_true2, y_pred2)
        return auc_dict, loss_dict
    
    def train(self, epochs, opt):
        self.network = CFIM3_model.getModel(opt["model"], opt["model_opt"]).to(self.device)
        self.network.load_state_dict(torch.load(self.rewind_model_dir))
        self.load_mask_params(self.network, self.rewind_epoch)  
        self.network.ticket=True
        best_val_auc = 0.0
        cur_auc = 0.0
        early_stop = False
        self.optim = CFIM3_model.getOptim(self.network, "adam", self.r_lr, self.r_l2)[:1]
        self.logger.info("-----------------Begin Train-----------------")
        self.logger.info("Ticket:{t}".format(t=self.network.ticket))
        
        for epoch_idx in range(int(epochs)):
            train_loss = .0
            step = 0
            self.logger.info("-----------------Train-----------------")
            for feature, label1, label2, domain in self.ds:
                loss = self.train_on_batch(label1, label2, feature, domain)
                train_loss += loss
                step += 1
                if step % 100 == 0:
                    self.logger.info("[Epoch {epoch:d} | Step :{setp:d} | Train Loss:{loss:.6f}".
                          format(epoch=epoch_idx, setp=step, loss=loss))
            train_loss /= step
            
            self.logger.info("-----------------Valuation-----------------")
            val_auc_dict, val_loss_dict = self.evaluate_test("validation")
            val_auc, val_loss = 0, 0
            for d in self.domain_list:
                val_auc += (val_auc_dict[d][1] + val_auc_dict[d][2])
                val_loss += (val_loss_dict[d][1] + val_loss_dict[d][2])
            val_auc = val_auc / 6
            val_loss = val_loss / 6
            self.logger.info(
                "[Epoch {epoch:d} | Train Loss:{loss:.6f} | Val AUC:{val_auc:.6f}, Val Loss:{val_loss:.6f}".
                    format(epoch=epoch_idx, loss=train_loss, val_auc=val_auc, val_loss=val_loss))
            if val_auc > cur_auc:
                cur_auc = val_auc
                best_val_auc = val_auc
                torch.save(self.network.state_dict(), self.model_dir)
            else:
                self.network.load_state_dict(torch.load(self.model_dir))
                self.network.to(self.device)
                early_stop = True
                self.logger.info("-----------------Test-----------------")
                te_auc_dict, te_loss_dict = self.evaluate_test("test")
                test_auc, test_loss = 0., 0.
                for d in self.domain_list:
                    test_auc += (te_auc_dict[d][1] + te_auc_dict[d][2])
                    test_loss += (te_loss_dict[d][1] + te_loss_dict[d][2])
                    self.logger.info(
                        "Early stop at epoch {epoch:d}|Domain {d:d}| Test T1_AUC: {te_auc_t1:.6f}, Test T1_Loss:{te_loss_t1:.6f}, Test T2_AUC: {te_auc_t2:.6f}, Test T2_Loss:{te_loss_t2:.6f}".
                            format(epoch=epoch_idx, d=d, te_auc_t1=te_auc_dict[d][1], te_loss_t1=te_loss_dict[d][1],
                                   te_auc_t2=te_auc_dict[d][2], te_loss_t2=te_loss_dict[d][2]))
                test_auc /= 6
                test_loss /= 6
                self.logger.info("Average AUC:{ave_auc:.6f},Average Loss:{ave_loss:.6f}".format(ave_auc=test_auc, ave_loss=test_loss))
                break
                
        if not early_stop:
            self.logger.info("-----------------Test-----------------")
            te_auc_dict, te_loss_dict = self.evaluate_test("test")
            test_auc, test_loss = 0., 0.
            for d in self.domain_list:
                test_auc += (te_auc_dict[d][1] + te_auc_dict[d][2])
                test_loss += (te_loss_dict[d][1] + te_loss_dict[d][2])
                self.logger.info(
                    "Final Domain {d:d}| Test T1_AUC: {te_auc_t1:.6f}, Test T1_Loss:{te_loss_t1:.6f}, Test T2_AUC: {te_auc_t2:.6f}, Test T2_Loss:{te_loss_t2:.6f}".
                        format(epoch=epoch_idx, d=d, te_auc_t1=te_auc_dict[d][1], te_loss_t1=te_loss_dict[d][1],
                               te_auc_t2=te_auc_dict[d][2], te_loss_t2=te_loss_dict[d][2]))
            test_auc /= 6
            test_loss /= 6
            self.logger.info("Average AUC:{ave_auc:.6f},Average Loss:{ave_loss:.6f}".format(ave_auc=test_auc, ave_loss=test_loss))

    def save_mask_params(self, model, rewind):
        if rewind:
            torch.save({
                'embedding_state_dict': model.embedding.state_dict(),
                
                'domain_hypernet_state_dict': model.domain_hypernet.state_dict(),
                'task_hypernet_state_dict':model.task_hypernet.state_dict(),
                'domain1_mask_state_dict': model.domain1_mask.state_dict(),
                'domain2_mask_state_dict': model.domain2_mask.state_dict(),
                'domain3_mask_state_dict': model.domain3_mask.state_dict(),
                'task1_mask_state_dict': model.task1_mask.state_dict(),
                'task2_mask_state_dict': model.task2_mask.state_dict(),
                'domain_fuse_F_state_dict': model.domain_fuse_F.state_dict()
            }, self.mask_params_path)
        else:
            torch.save({
                'domain_hypernet_state_dict': model.domain_hypernet.state_dict(),
                'task_hypernet_state_dict':model.task_hypernet.state_dict(),
                'domain1_mask_state_dict': model.domain1_mask.state_dict(),
                'domain2_mask_state_dict': model.domain2_mask.state_dict(),
                'domain3_mask_state_dict': model.domain3_mask.state_dict(),
                'task1_mask_state_dict': model.task1_mask.state_dict(),
                'task2_mask_state_dict': model.task2_mask.state_dict(),
                'domain_fuse_F_state_dict': model.domain_fuse_F.state_dict()
            }, self.mask_params_path)

    def load_mask_params(self, model, rewind):
        checkpoint = torch.load(self.mask_params_path)
        if rewind:
            model.domain_task_embedding.load_state_dict(checkpoint['embedding_state_dict'])
        model.domain_hypernet.load_state_dict(checkpoint['domain_hypernet_state_dict'])
        model.task_hypernet.load_state_dict(checkpoint['task_hypernet_state_dict'])
        model.domain1_mask.load_state_dict(checkpoint['domain1_mask_state_dict'])
        model.domain2_mask.load_state_dict(checkpoint['domain2_mask_state_dict'])
        model.domain3_mask.load_state_dict(checkpoint['domain3_mask_state_dict'])
        model.task1_mask.load_state_dict(checkpoint['task1_mask_state_dict'])
        model.task2_mask.load_state_dict(checkpoint['task2_mask_state_dict'])
        model.domain_fuse_F.load_state_dict(checkpoint['domain_fuse_F_state_dict'])

def main():
    sys.path.extend(["./modules", "./dataloader", "./utils"])
    if args.dataset.lower() == "kuairand-pure":
        field_dim = trainUtils.get_stats("./data/kuairand-pure/stats")
        data_dir = "./data/kuairand-pure/threshold"
        field = len(field_dim)
        feature = sum(field_dim)
    elif args.dataset.lower() == "ali-ccp":
        field_dim = trainUtils.get_stats("./data/ali-ccp/stats")
        data_dir = "./data/ali-ccp/tfrecord"
        field = len(field_dim)
        feature = sum(field_dim)
    else:
        print('error dataset')

    model_opt={
        "latent_dim":args.dim, "feat_num":feature, "field_num":field,
        "mlp_dropout":args.mlp_dropout, "use_bn": args.mlp_bn, "mlp_dims":args.mlp_dims,
        "cross":args.cross, "domain_list": args.domain_list, "task_num": args.task_num,
        "mask_weight_initial": args.mask_weight_init, "init_thre": args.init_thre,"p":args.p
        }

    opt={
        "model_opt":model_opt, "dataset":args.dataset, "model":args.model, "lr":args.lr, "l2":args.l2,
        "bsize":args.bsize, "optimizer":args.optim, "data_dir":data_dir,"save_dir":args.save_dir,
        "cuda":args.cuda, "search_epoch": args.search_epoch, "rewind_epoch": args.rewind_epoch,
        "final_temp": args.final_temp, "lambda1": args.lambda1,"r_lr": args.r_lr, "r_l2":args.r_l2
        }
    print(opt)
    trainer = Trainer(opt)
    trainer.search()
    trainer.train(args.max_epoch, opt)
    
if __name__ == "__main__":
    """
    python CFIM3_Trainer.py --dataset 'kuairand-pure' --model 'deepfm'   
    """
    main()
