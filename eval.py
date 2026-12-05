import numpy as np

from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch import optim
import torch.utils.data as Data
from utils.data_prepare import mirror_hsi
from utils.data_prepare import choose_train_and_test
from utils.data_prepare import train_and_test_data, train_and_test_label
from utils.train_utils import getClassOutputForEachClass
from utils.data_prepare import applyPCA
from utils.train_utils import train, test, valid, output_metric, class_accuracy_percent
from utils.download_dataset import downloadAndLoadDataset
from utils.load_model import model_loader, checkpoint_path
from train import get_base_args


def get_args():
    parser = get_base_args()
    # wandb 
    parser.add_argument("--wandb_mode", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument('--wandb_project', type=str, default='QHSIC_sfinal_studyf', help='wandb project name')

    args = parser.parse_args()
    return args

def main():
    """
    Load the saved model and evaluate it on the test set without quantizing it.
    """ 
    args = get_args()

    if args.wandb_mode != 'disabled':
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "wandb is not installed. Use --wandb_mode disabled or install wandb."
            ) from exc
        wandb.init(
            project = args.wandb_project,
            name = f"{args.model}_{args.spectral}_{args.dataset}_s{args.seed}" if args.model == 'new' else f"{args.model}_{args.dataset}",
            mode = args.wandb_mode,
            config = vars(args)
        )

    print("*****************************************************************")
    print("Printing All Arguments:")
    print("*****************************************************************")
    for arg in vars(args):
        if arg == 'train_num' and getattr(args, arg) == 20 and args.dataset == 'Indian':
            print(f"{arg}: 10")
            print("For Indian Pines, the train number value is set to 10 per class")
        else:
            print(f"{arg}: {getattr(args, arg)}")
    print("*****************************************************************")

    # Load data
    data, label = downloadAndLoadDataset(args.dataset)
    num_classes = int(np.max(label))

    # apply normalization
    shapeor = data.shape
    data = data.reshape(np.prod(data.shape[:2]), np.prod(data.shape[2:]))

    std_scaler = StandardScaler()
    std_data = std_scaler.fit_transform(data)
    data = std_data.reshape(shapeor)

    if args.pca_band != 0:
        data, pca = applyPCA(data, numComponents=args.pca_band)

    # data size
    height, width, band = data.shape
    print("height={0}, width={1}, band={2}".format(height, width, band))

    mirror_data = mirror_hsi(height, width, band, data, patch_size=args.patch_size)

    if args.dataset == 'Indian': # hardcoding cause a class in indian Pines has only 20 samples
        train_num = 10
    else:
        train_num= args.train_num
    total_pos_train, total_pos_test, total_pos_valid, number_train, number_test, number_valid = choose_train_and_test(
        label, num_train_per_class=train_num, seed=args.seed,
        disjoint_valid=getattr(args, 'disjoint_valid', False), num_valid_per_class=getattr(args, 'val_num', 20)
    )

    _, x_test, _ = train_and_test_data(
        mirror_data, band, total_pos_train, total_pos_test, total_pos_valid, patch_size=args.patch_size
    )
    _, y_test, _ = train_and_test_label(number_train, number_test, number_valid, num_classes)

    if args.model == 'new':
        x_test = torch.from_numpy(x_test).type(torch.FloatTensor)
    else:
        x_test = torch.from_numpy(x_test.transpose(0, 3, 1, 2)).type(torch.FloatTensor)
    if args.model == 'mvit' or args.model == 'mf':
        x_test = x_test.unsqueeze(1)
    print(x_test.shape)
    y_test = torch.from_numpy(y_test).type(torch.LongTensor)  
    test_label = Data.TensorDataset(x_test, y_test)

    print("*****************************************************************")
    print(f"x_test shape: {x_test.shape}")
    print("*****************************************************************")

    test_loader = Data.DataLoader(test_label, batch_size=args.batch_size, shuffle=False)

    saved_path = checkpoint_path(args)

    band = band if args.pca_band == 0 else args.pca_band
    model = model_loader(args, num_class=num_classes, band_load=band)
    model.load_state_dict(torch.load(saved_path))
    model.eval()

    print("started testing model")
    test_tar, test_pre = test(model, test_loader)
    OA, AA_mean, kappa, AA = output_metric(test_tar, test_pre)

    # get per-class accuracy for the original-precision model
    class_acc = class_accuracy_percent(test_tar, test_pre, num_classes)
    
    if args.model == 'mvit':
        model_name = 'MViT'
    elif args.model == 'ssm':
        model_name = 'SpectralSpacialMamba'
    elif args.model == 'sf':
        model_name = 'SpectralFormer'
    elif args.model == 'mf':
        model_name = 'MassFormer'
    elif args.model == 'new':
        model_name = f'SpecDelta-stem{args.stem}-{args.spectral}'

    results = {
        'model_name_full' : model_name,
        'OA': OA * 100,
        'AA': AA_mean * 100,
        'Kappa': kappa * 100,
        **getClassOutputForEachClass( class_acc),
    }

    print("*****************************************************************")
    print("Final Results:")
    print("*****************************************************************")
    for key, value in results.items():
        print(f"{key}: {value}")

    if args.wandb_mode != 'disabled':
        wandb.log(results)
        wandb.finish()

if __name__ == "__main__":
    main()
    