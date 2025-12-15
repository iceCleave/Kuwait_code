## Code Usage

### Multi-source data fusion
For this part, fuse your own data following the methodology described in the paper.

### data-augmentation
Augment the images of different fault types in batches using IVQ-VAE.

### multi-fault diagnosis
1. In the `train.py` script, set the `--data-path` argument to the path of your data folder.
2. After setting the dataset path (`--data-path`) and the pre-trained weights path (`--weights`), you can run the `train.py` script to start training.
3. Each class should correspond to a separate folder. Make sure to set the `num_classes` in the training script to the number of classes in your dataset.