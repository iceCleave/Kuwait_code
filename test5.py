import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from VQ_VAE import Model
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def save_image(img, folder_path, img_name, dpi=100):
    """Save a single image to the specified folder with a given name."""
    npimg = img.numpy()
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    # Create figure without padding and set dpi for resolution control
    fig, ax = plt.subplots(figsize=(88 / dpi, 88 / dpi), dpi=dpi)  # Ensure the resolution matches the image size
    ax.imshow(np.transpose(npimg, (1, 2, 0)), interpolation='nearest')
    ax.axis('off')

    # Remove padding and save the image with tight bounding box
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(os.path.join(folder_path, img_name), bbox_inches='tight', pad_inches=0)
    plt.close()


class Process:
    def __init__(self, data_dir, batch_size=0, num_training_iteration=0, num_hiddens=0, num_residual_layers=0,
                 num_residual_hiddens=0, num_embeddings=0, embedding_dim=0, commitment_cost=0, decay=0.99,
                 device="cuda", learning_rate=0):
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
        self.load_model()
        self.img_counter = 1  # 用于为生成图片编号

    def load_dataset(self, target_class=None):
        transform = transforms.Compose([
            transforms.Resize((88, 88)),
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

        self.data_loader = DataLoader(dataset,
                                      batch_size=self.batch_size,
                                      shuffle=True,
                                      pin_memory=True)

    def load_model(self):
        self.model = Model(self.num_hiddens, self.num_residual_layers, self.num_residual_hiddens,
                           self.num_embeddings, self.embedding_dim, self.commitment_cost, self.decay).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, amsgrad=False)

    def train(self):
        self.model.train()
        train_res_recon_error = []
        train_res_perplexity = []
        train_res_kl_divergence = []  # 用于记录 KL 散度

        for i in range(self.num_training_iteration):
            for data, _ in self.data_loader:
                data = data.to(self.device)
                self.optimizer.zero_grad()

                vq_loss, data_recon, perplexity = self.model(data)
                recon_error = F.mse_loss(data_recon, data)

                # KL 散度计算
                p_distribution = F.softmax(data, dim=1)
                q_distribution = F.softmax(data_recon, dim=1)
                kl_divergence = F.kl_div(q_distribution.log(), p_distribution, reduction="batchmean")

                loss = recon_error + vq_loss
                loss.backward()
                self.optimizer.step()

                # 保存每次的评价指标
                train_res_recon_error.append(recon_error.item())
                train_res_perplexity.append(perplexity.item())
                train_res_kl_divergence.append(kl_divergence.item())

            # 每 100 次迭代打印日志
            if (i + 1) % 100 == 0:
                print(f'{i + 1} iterations')
                print(f'recon_error: {np.mean(train_res_recon_error[-100:]):.3f}')
                print(f'perplexity: {np.mean(train_res_perplexity[-100:]):.3f}')
                print(f'kl_divergence: {np.mean(train_res_kl_divergence[-100:]):.3f}')
                print()

    def eval(self):
        self.model.eval()
        save_path_reconstructed = './new/reconstructed/'
        save_path_originals = './new/originals/'

        if not os.path.exists(save_path_reconstructed):
            os.makedirs(save_path_reconstructed)
        if not os.path.exists(save_path_originals):
            os.makedirs(save_path_originals)

        print("Evaluating and generating images...")

        for data, _ in self.data_loader:
            data = data.to(self.device)

            # 编码解码过程
            vq_output_eval = self.model._pre_vq_conv(self.model._encoder(data))
            _, quantized, _, _ = self.model._vq_vae(vq_output_eval)
            reconstructed_images = self.model._decoder(quantized)

            # 添加轻微扰动以生成第二张图片
            perturbed_quantized = quantized + torch.randn_like(quantized) * 0.0001
            perturbed_reconstructed_images = self.model._decoder(perturbed_quantized)

            # 保存原始图片和两张重建图片
            for original_img, reconstructed_img, perturbed_reconstructed_img in zip(data, reconstructed_images,
                                                                                    perturbed_reconstructed_images):
                original_img = torch.clamp(original_img.cpu().data + 0.5, 0, 1)
                save_image(original_img, save_path_originals, f"{self.img_counter}.png")

                reconstructed_img = torch.clamp(reconstructed_img.cpu().data + 0.5, 0, 1)
                save_image(reconstructed_img, save_path_reconstructed, f"{self.img_counter}_1.png")

                perturbed_reconstructed_img = torch.clamp(perturbed_reconstructed_img.cpu().data + 0.5, 0, 1)
                save_image(perturbed_reconstructed_img, save_path_reconstructed, f"{self.img_counter}_2.png")

                self.img_counter += 1

    def run(self, target_class=None):
        self.load_dataset(target_class)
        self.train()
        self.eval()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = "./data/my_dataset"  # 数据集路径
    batch_size = 48
    num_training_iteration = 300
    num_hiddens = 200  # 128->64
    num_residual_hiddens = 32
    num_residual_layers = 2
    embedding_dim = 64
    num_embeddings = 256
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

    # 读取 class_0 并生成相同数量的图片
    mytest.run(target_class="class_3")


if __name__ == "__main__":
    main()
    print("All done!")
