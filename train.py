import os
import random
import argparse
import time
import torch
import math
import numpy as np
from tqdm import tqdm
from utils import time_string, convert_secs2time, AverageMeter, normalize
from lib.TSRNet import TSRNet
from lib.TSRNet_time import TSRNet_time
from dataloader import TrainSet, TestSet
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
import copy
import warnings
import matplotlib.pyplot as plt


def main(args):
    if args.seed is None:
        args.seed = random.randint(1, 10000)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    else:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    print("args: ", args)

    # load dataset
    kwargs = {'num_workers': 2, 'pin_memory': True} if use_cuda else {}

    dset = TrainSet(folder=args.data_path)  # 8515, 5000, 12
    train_loader = torch.utils.data.DataLoader(dset, batch_size=args.batch_size, shuffle=True, **kwargs)

    dtset = TestSet(folder=args.data_path)  # 2155, 5000, 12
    test_loader = torch.utils.data.DataLoader(dtset, batch_size=1, shuffle=False, **kwargs)
    labels = np.load(os.path.join(args.data_path, 'label.npy'))

    # load model
    if args.spec:
        model = TSRNet(enc_in=args.dims).to(device)
    else:
        model = TSRNet_time(enc_in=args.dims).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)  # 可以用来计算参与训练的参数量
    print(f"Total trainable parameters: {round(n_parameters * 1e-6, 2)} M")

    # continue training
    if args.pth_path is not None:
        checkpoint = torch.load(args.pth_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    # start training
    start_time = time.time()
    epoch_time = AverageMeter()

    old_auc_result = 0
    best_ap = 0
    best_f1 = 0
    for epoch in range(0, args.epochs + 1):
        adjust_learning_rate(optimizer, args.lr, epoch, args)
        need_hour, need_mins, need_secs = convert_secs2time(epoch_time.avg * (args.epochs - epoch))
        need_time = '[Need: {:02d}:{:02d}:{:02d}]'.format(need_hour, need_mins, need_secs)
        print(' {:3d}/{:3d} ----- [{:s}] {:s}'.format(epoch, args.epochs, time_string(), need_time))
        epoch_time.update(time.time() - start_time)
        start_time = time.time()

        # 训练阶段
        train(args, model, epoch, train_loader, optimizer)

        # 测试阶段
        auc_result, ap, F1 = test(args, model, test_loader, labels)

        # 如果 AUC 更好，则保存模型和记录对应 AP
        if auc_result > old_auc_result:
            old_auc_result = auc_result
            best_ap = ap
            best_f1 = F1
            if args.save_model == 1:
                # 保存模型
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()},
                    os.path.join(args.save_path, 'TSRNet-%d.pt' % epoch))

    # 最终打印最佳指标
    print("Final best AUC: %.4f | Corresponding AP: %.4f| F1: %.4f" % (old_auc_result, best_ap, best_f1))


def train(args, model, epoch, train_loader, optimizer):
    model.train()
    total_losses = AverageMeter()
    for i, (time_ecg, spectrogram_ecg) in tqdm(enumerate(train_loader)):
        # i : bs
        # time_ecg : 32,4800,12
        # spectrogram_ecg : 32, 63, 78, 12
        optimizer.zero_grad()
        # time branch
        time_ecg = time_ecg.float().to(device)  # (32, 4800, 12)
        bs, time_length, dim = time_ecg.shape
        mask_time = copy.deepcopy(time_ecg)
        # mask_time : 32, 4800, 12
        mask = torch.zeros((bs, time_length, 1), dtype=torch.bool).to(device)
        # mask : 32, 4800, 1
        patch_length = time_length // 100  # 48
        # 在 mask 中随机选择 args.mask_ratio_time 个小块进行遮蔽（设置为 1，表示遮蔽）
        for j in random.sample(range(0, 100), args.mask_ratio_time):
            mask[:, j * patch_length:(j + 1) * patch_length] = 1  # (32, 48, 1)
        mask_time = torch.mul(mask_time, ~mask)

        if args.spec:
            # spectrogram branch
            spec_ecg = spectrogram_ecg.float().to(device)  # (32, 63, 66, 12)
            bs, freq_dim, time_dim, dim = spec_ecg.shape
            mask_spec = copy.deepcopy(spec_ecg)
            # add mask to spectrogram ecg
            mask = torch.zeros((bs, freq_dim, time_dim, 1), dtype=torch.bool).to(device)
            patch_length = 1
            for j in random.sample(range(0, 66), args.mask_ratio_spec):
                mask[:, :, j * patch_length:(j + 1) * patch_length, :] = 1  # (32, 63, 1, 1)
            mask_spec = torch.mul(mask_spec, ~mask)

            (gen_time, time_var) = model(mask_time, mask_spec)

            # loss time ecg
            time_err = (gen_time - time_ecg) ** 2
            l_time = torch.mean(torch.exp(-time_var) * time_err) + torch.mean(time_var)
            loss = l_time
        else:
            (gen_time, time_var) = model(mask_time)  # mask_time (32, 4800, 12)
            # gem_time (32, 4800, 12) time_var (32, 4800, 1)

            # 超参数设置
            lambda_smooth = 0.01  # 时间平滑的正则化系数
            lambda_var_smooth = 0.1  # 不确定性平滑的正则化系数

            # 原始误差计算
            time_err = (gen_time - time_ecg) ** 2  # (32, 4800, 12)
            uncertainty_weight = torch.exp(-time_var)  # 自适应权重
            l_time = torch.mean(uncertainty_weight * time_err) + torch.mean(time_var)

            # 时间平滑误差计算
            gen_time_shift = gen_time[:, 1:, :]  # 向后平移一位 (32, 4799, 12)
            gen_time_original = gen_time[:, :-1, :]  # 原始位置 (32, 4799, 12)
            time_var_shift = time_var[:, 1:, :]  # (32, 4799, 1)
            time_var_original = time_var[:, :-1, :]  # (32, 4799, 1)

            # 计算相邻时间步的差异
            time_diff_pred = gen_time_shift - gen_time_original  # (32, 4799, 12)
            time_var_diff = time_var_shift - time_var_original  # (32, 4799, 1)

            # 加入时间步平滑正则
            smooth_err = time_diff_pred ** 2
            l_smooth = torch.mean(torch.exp(-time_var_original) * smooth_err)

            # 加入不确定性变化正则
            var_smooth_err = time_var_diff ** 2
            l_var_smooth = torch.mean(torch.exp(-time_var_original) * var_smooth_err)

            # 最终损失函数
            loss = l_time + lambda_smooth * l_smooth + lambda_var_smooth * l_var_smooth

        loss.backward()
        optimizer.step()

        total_losses.update(loss.item(), bs)

    print(('Train Epoch: {} Total_Loss: {:.6f}'.format(epoch, total_losses.avg)))


def adjust_learning_rate(optimizer, init_lr, epoch, args):
    """Decay the learning rate based on schedule"""
    cur_lr = init_lr * 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = cur_lr


if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description='ECG Anomaly Detection based on Signal and Spectrogram Restoration')
    parser.add_argument('--data_path', type=str,
                        default=r'G:\心电图项目\人工智能\12导联\无监督\Simple Framework for Real-time ECG Anomaly Detection with '
                                r'Multimodal Time and Spectrogram Restoration Network\TSRNet-main\data')
    parser.add_argument('--epochs', type=int, default=40, help='maximum training epochs')
    parser.add_argument('--dims', type=int, default=12, help='dimension of the input data')
    parser.add_argument('--save_model', type=int, default=1, help='0 for discard, 1 for save model')
    parser.add_argument('--save_path', type=str,
                        default=r'G:\心电图项目\人工智能\12导联\无监督\Simple Framework for Real-time ECG Anomaly Detection with '
                                r'Multimodal Time and Spectrogram Restoration Network\TSRNet-main\ckpt')
    parser.add_argument('--mask_ratio_time', type=int, default=30,
                        help='mask ratio for self-restoration in time branch')
    parser.add_argument('--mask_ratio_spec', type=int, default=20,
                        help='mask ratio for self-restoration in spectrogram branch')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate for optimizer')
    parser.add_argument('--seed', type=int, default=668, help='manual seed')
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--spec", default=False)
    parser.add_argument("--pth_path", type=str, default=None)
    parser.add_argument("--mask_loss", default=False)  # Peak-based Error

    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    device = "cuda:" + args.gpu if use_cuda else 'cpu'
    main(args)
