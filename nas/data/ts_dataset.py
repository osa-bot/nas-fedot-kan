import os

import numpy as np

from nas.data.time_series_preprocessing import multi_output_tensor


# from torchcnnbuilder.preprocess.time_series import multi_output_tensor


def create_test_train_sea_dataset(root, train_size=0.8):
    files = sorted(os.listdir(root))[::7]  # every 7th file: once a week
    train_size = int(len(files) * train_size)

    pictures = [
        np.load(os.path.join(root, f))
        for f in files
    ]
    pictures = np.array(pictures)
    train_pictures, test_pictures = pictures[:train_size, :, :], pictures[train_size:, :, :]
    train_dataset = multi_output_tensor(train_pictures, pre_history_len=104, forecast_len=52)
    test_dataset = multi_output_tensor(test_pictures, pre_history_len=104, forecast_len=52)

    # for d in [train_dataset, test_dataset]:
    #     # Move to GPU
    #     d.tensors = [t.cuda() for t in d.tensors]
       
    return train_dataset, test_dataset


if __name__ == '__main__':
    train_dataset, test_dataset = create_test_train_sea_dataset(r"C:\dev\aim\datasets\sea\laptev")
    print(train_dataset.tensors[0].shape)
    print(train_dataset.tensors[0].element_size() * train_dataset.tensors[0].nelement())
