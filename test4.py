import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
import umap
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.utils import make_grid
from torchvision.datasets import ImageFolder
from VQ_VAE import Model
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def show(img, save_img=None):
    npimg = img.numpy()
    fig = plt.figure(figsize=(4, 4))  # 每次绘制单张图片
    plt.imshow(np.transpose(npimg, (1, 2, 0)), interpolation='nearest')
    plt.axis('off')
    if save_img:
        save_path = './new/'  # 保存到 new 文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        plt.savefig(save_path + save_img, bbox_inches='tight', pad_inches=0)
    plt.close()


class Process():
    def __init__(self, data_dir, batch_size=0, num_training_iteration=0, num_hiddens=0, num_residual_layers=0,
                 num_residual_hiddens=0, num_embeddings=0, embedding_dim=0, commitment_cost=0, decay=0.99,
                 device="cuda", learning_rate=0, train_split=0.8):
        super(Process, self).__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_training_iteration = num_training_iteration
        self.num_hiddens = num_hiddens
        self.num_residual_layers = num_residual_layers
        self.num_residual_hiddens = num_residual_hiddens
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.device = device
        self.learning_rate = learning_rate
        self.train_split = train_split
        self.load_model()

    def load_dataset(self, target_class=None):
        transform = transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
        ])

        dataset = ImageFolder(root=self.data_dir, transform=transform)

        # 如果指定了目标类别，则筛选数据
        if target_class:
            class_idx = dataset.class_to_idx[target_class]  # 获取目标类别的索引
            filtered_indices = [i for i, (_, label) in enumerate(dataset.samples) if label == class_idx]
            dataset.samples = [dataset.samples[i] for i in filtered_indices]
            dataset.targets = [dataset.targets[i] for i in filtered_indices]

        train_size = int(self.train_split * len(dataset))
        test_size = len(dataset) - train_size
        self.training_data, self.validation_data = random_split(dataset, [train_size, test_size])

        self.training_loader = DataLoader(self.training_data,
                                          batch_size=self.batch_size,
                                          shuffle=True,
                                          pin_memory=True)

        self.validation_loader = DataLoader(self.validation_data,
                                            batch_size=16,
                                            shuffle=False,
                                            pin_memory=True)

    def load_model(self):
        self.model = Model(self.num_hiddens, self.num_residual_layers, self.num_residual_hiddens,
                           self.num_embeddings, self.embedding_dim, self.commitment_cost, self.decay).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, amsgrad=False)

    def train(self):
        self.model.train()
        train_res_recon_error = []
        train_res_perplexity = []

        for i in range(self.num_training_iteration):
            data, _ = next(iter(self.training_loader))  # data, label
            data = data.to(self.device)
            self.optimizer.zero_grad()

            vq_loss, data_recon, perplexity = self.model(data)
            recon_error = F.mse_loss(data_recon, data)  # 计算源图像和重建图像的重建损失
            loss = recon_error + vq_loss
            loss.backward()
            self.optimizer.step()

            train_res_recon_error.append(recon_error.item())  # 记录重建损失
            train_res_perplexity.append(perplexity.item())

            if (i + 1) % 100 == 0:
                print('%d iterations' % (i + 1))
                print('recon_error: %.3f' % np.mean(train_res_recon_error[-100:]))
                print('perplexity: %.3f' % np.mean(train_res_perplexity[-100:]))
                print()

        train_res_recon_error_smooth = savgol_filter(train_res_recon_error, 201, 7)
        train_res_perplexity_smooth = savgol_filter(train_res_perplexity, 201, 7)

        f = plt.figure(figsize=(16, 8))
        ax = f.add_subplot(1, 2, 1)
        ax.plot(train_res_recon_error_smooth)
        ax.set_yscale('log')
        ax.set_title('Smoothed NMSE.')
        ax.set_xlabel('iteration')
        ax = f.add_subplot(1, 2, 2)
        ax.plot(train_res_perplexity_smooth)
        ax.set_title('Smoothed Average codebook usage (perplexity).')
        ax.set_xlabel('iteration')
        save_path = './new/'
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        plt.savefig(save_path + 'metric5.png')

    def eval(self):
        self.model.eval()
        valid_originals, _ = next(iter(self.validation_loader))  # 取32个样本进行测试
        valid_originals = valid_originals.to(self.device)

        vq_output_eval = self.model._pre_vq_conv(self.model._encoder(valid_originals))
        _, valid_quantize, _, _ = self.model._vq_vae(vq_output_eval)
        valid_reconstructions = self.model._decoder(valid_quantize)

        # 限制为 batch 中的前 16 张图片，避免灰色填充
        valid_reconstructions = valid_reconstructions[:16]
        valid_originals = valid_originals[:16]

        save_path = './new/reconstructed/'  # 保存重建图片的文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 保存每张重建的图片
        for idx, img in enumerate(valid_reconstructions):
            show(torch.clamp(img.cpu().data + 0.5, 0, 1), save_img=f"reconstructed_{idx + 1}.png")

        save_path = './new/originals/'  # 保存原始图片的文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 保存每张原始图片
        for idx, img in enumerate(valid_originals):
            show(torch.clamp(img.cpu().data + 0.5, 0, 1), save_img=f"original_{idx + 1}.png")

        # 绘制embedding space
        proj = umap.UMAP(n_neighbors=3, min_dist=0.1,
                         metric='cosine').fit_transform(self.model._vq_vae._embedding.weight.data.cpu())
        fig = plt.figure(figsize=(16, 8))
        plt.scatter(proj[:, 0], proj[:, 1], alpha=0.3)
        save_path = './new/'
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        plt.savefig(save_path + "Embedding5.png")

    def run(self, target_class=None):
        self.load_dataset(target_class)
        self.train()
        self.eval()


def main():
    # device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = "./data/my_dataset"  # 替换为本地图片数据文件夹路径
    batch_size = 48
    num_training_iteration = 5000
    num_hiddens = 128
    num_residual_hiddens = 32
    num_residual_layers = 2
    embedding_dim = 64
    num_embeddings = 3000
    commitment_cost = 0.25
    decay = 0.99
    learning_rate = 1e-3

    mytest = Process(data_dir=data_dir,
                     batch_size=batch_size,
                     num_training_iteration=num_training_iteration,
                     num_hiddens=num_hiddens,
                     num_residual_layers=num_residual_layers,
                     num_residual_hiddens=num_residual_hiddens,
                     num_embeddings=num_embeddings,
                     embedding_dim=embedding_dim,
                     commitment_cost=commitment_cost,
                     decay=decay,
                     device=device,
                     learning_rate=learning_rate
                     )

    # 指定目标类别进行训练和评估
    mytest.run(target_class="class_0")  # 替换为您希望的数据类别名称


if __name__ == "__main__":
    main()
    print("All done!")
