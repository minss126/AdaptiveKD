import os
import numpy as np
import torch
import torch.utils.data as data
from torchvision import transforms

from datasets.cifar10 import CIFAR10_truncated
from datasets.cifar100 import CIFAR100_truncated
from datasets.folder import ImageFolder_custom
from datasets.wrapper import AugmentedDatasetWrapper

def _restrict_cifar100_classes(train_ds, test_ds, class_count, subset_seed):
    class_count = int(class_count)
    if class_count <= 0 or class_count == 100:
        return
    if class_count < 2 or class_count > 100:
        raise ValueError("--cifar100_class_count must be 0 or an integer in [2, 100].")

    rng = np.random.default_rng(int(subset_seed))
    original_classes = rng.permutation(100)[:class_count]
    remap = np.full(100, -1, dtype=np.int64)
    remap[original_classes] = np.arange(class_count, dtype=np.int64)

    for dataset in (train_ds, test_ds):
        targets = np.asarray(dataset.target, dtype=np.int64)
        keep = remap[targets] >= 0
        dataset.data = dataset.data[keep]
        dataset.target = remap[targets[keep]]

        dataset.original_class_ids = original_classes.tolist()

def get_global_dataset(args):
    if args.dataset == 'cifar10':
        normalize = transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]])

        transform_train = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),

                transforms.ToTensor(),
                normalize
            ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            normalize])

        train_ds = CIFAR10_truncated(args.datadir, train=True, transform=transform_train, download=True)
        val_ds = None
        test_ds = CIFAR10_truncated(args.datadir, train=False, transform=transform_test, download=True)
    elif args.dataset == 'cifar100':
        normalize = transforms.Normalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343],
                                             std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])

        transform_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),

            transforms.ToTensor(),
            normalize,
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            normalize,
            ])

        train_ds = CIFAR100_truncated(args.datadir, train=True, transform=transform_train, download=True)
        val_ds = None
        test_ds = CIFAR100_truncated(args.datadir, train=False, transform=transform_test, download=True)
        _restrict_cifar100_classes(
            train_ds,
            test_ds,
            getattr(args, 'cifar100_class_count', 0),
            getattr(args, 'cifar100_subset_seed', 0),
        )
    elif args.dataset == 'tinyimagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),

            transforms.ToTensor(),
            transforms.Normalize((0.4802,0.4481,0.3975), (0.2770,0.2691,0.2821)),

        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4802,0.4481,0.3975), (0.2770,0.2691,0.2821)),

        ])

        train_ds = ImageFolder_custom(os.path.join(args.datadir, 'train'), transform=transform_train)
        val_ds = None
        test_ds = ImageFolder_custom(os.path.join(args.datadir, 'val'), transform=transform_test)
    elif args.dataset == 'imagenet100_64':
        transform_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),

            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        transform_test = transforms.Compose([
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        train_ds = ImageFolder_custom(os.path.join(args.datadir, 'train'), transform=transform_train)
        val_ds = None
        test_ds = ImageFolder_custom(os.path.join(args.datadir, 'val'), transform=transform_test)
    else:
        raise ValueError(f"Unsupported paper dataset: {args.dataset}")

    return train_ds, val_ds, test_ds

def record_net_data_stats(y_train, net_dataidx_map, logger):
    net_cls_counts = {}

    for net_i, dataidx in net_dataidx_map.items():
        unq, unq_cnt = np.unique(y_train[dataidx], return_counts=True)
        tmp = {unq[i]: unq_cnt[i] for i in range(len(unq))}
        net_cls_counts[net_i] = tmp

    data_list=[]
    for net_id, data in net_cls_counts.items():
        n_total=0
        for class_id, n_data in data.items():
            n_total += n_data
        data_list.append(n_total)
    print('mean:', np.mean(data_list))
    print('std:', np.std(data_list))

    return

def partition_data(global_train_dataset, args, logger):

    print("="*50)
    print(f"--- DEBUG: Starting data partitioning ---")
    print(f"--- DEBUG: Partition mode: {args.partition}")
    if args.partition != 'iid':
        print(f"--- DEBUG: Beta value: {args.beta}")
    print("="*50)

    if hasattr(global_train_dataset, 'targets'):

        y_train = global_train_dataset.targets

        if isinstance(y_train, torch.Tensor):
            y_train = y_train.numpy()

    elif hasattr(global_train_dataset, 'target'):

        y_train = global_train_dataset.target
        if isinstance(y_train, torch.Tensor):
            y_train = y_train.numpy()

    elif hasattr(global_train_dataset, 'samples'):

        y_train = np.array([s[1] for s in global_train_dataset.samples])

    else:
        raise ValueError("데이터셋에서 라벨(targets/target/samples)을 찾을 수 없습니다.")

    X_train = None

    n_train = len(y_train)

    if args.partition == "iid":
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, args.n_clients)
        net_dataidx_map = {i: batch_idxs[i] for i in range(args.n_clients)}

    elif args.partition == "noniid":
        min_size = 0

        try:
            K = global_train_dataset.num_classes
        except AttributeError:

            K = len(np.unique(y_train))
            print(f"Dataset has no 'num_classes'. Inferred K={K} from labels.")

        N = n_train

        net_dataidx_map = {}

        max_attempts = int(getattr(args, 'partition_max_attempts', 2000))
        if max_attempts <= 0:
            raise ValueError('--partition_max_attempts must be a positive integer.')

        shuffle_counts = 0
        while min_size < args.min_require_size:
            idx_batch = [[] for _ in range(args.n_clients)]
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(args.beta, args.n_clients))
                proportions = np.array([p * (len(idx_j) < N / args.n_clients) for p, idx_j in zip(proportions, idx_batch)])

                if proportions.sum() == 0:
                    proportions = np.ones(args.n_clients)
                    proportions = np.array([p * (len(idx_j) < N / args.n_clients) for p, idx_j in zip(proportions, idx_batch)])
                    if proportions.sum() == 0:

                         print(f"Warning: Class {k} cannot be distributed further.")
                         continue

                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]

                min_size = min(len(idx_j) for idx_j in idx_batch)

            shuffle_counts += 1
            if shuffle_counts >= max_attempts:
                print(
                    f'Shuffle limit ({max_attempts}) reached, '
                    f'min_size: {min_size}'
                )
                break
        print(f'shuffle_counts: {shuffle_counts}')

        if min_size < args.min_require_size:
            raise RuntimeError(
                "Non-IID Dirichlet partitioning failed after "
                f"{shuffle_counts} attempts: minimum client size={min_size}, "
                f"required={args.min_require_size}. No redistribution fallback "
                "was applied because it would alter the requested label "
                "distribution. Try a larger beta, fewer clients, or a smaller "
                "--min_require_size."
            )

        for j in range(args.n_clients):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

    elif args.partition == "noniid_balanced":

        try:
            K = global_train_dataset.num_classes
        except AttributeError:

            K = len(np.unique(y_train))
            print(f"Dataset has no 'num_classes'. Inferred K={K} from labels.")

        N = n_train

        net_dataidx_map = {i: np.array([], dtype='int64') for i in range(args.n_clients)}
        assigned_ids = []
        idx_batch = [[] for _ in range(args.n_clients)]

        num_data_per_client= max(1, int(N/args.n_clients))

        for i in range(args.n_clients):
            weights = torch.zeros(N)
            proportions = np.random.dirichlet(np.repeat(args.beta, K))
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                weights[idx_k]=proportions[k]

            if assigned_ids:
                 weights[assigned_ids] = 0.0

            non_assigned_count = (weights > 0).sum().item()
            current_num_data = min(num_data_per_client, non_assigned_count)

            if current_num_data <= 0:
                print(f"Warning: No data left to assign for client {i}.")
                continue

            idx_batch[i] = (torch.multinomial(weights, current_num_data, replacement=False)).tolist()
            assigned_ids.extend(idx_batch[i])

        for j in range(args.n_clients):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

    elif args.partition == "noniid_grouping":
        try:
            K = global_train_dataset.num_classes
        except AttributeError:
            K = len(np.unique(y_train))

        N = n_train
        n_clients = args.n_clients

        num_groups = getattr(args, 'partition_groups', 8)
        num_groups = min(num_groups, n_clients)

        clients_per_group = np.array_split(np.arange(n_clients), num_groups)

        max_mean, min_mean = 4.0, 0.5
        max_beta, min_beta = 5.0, 0.1

        mean_list = np.linspace(max_mean, min_mean, num_groups)
        beta_list = np.linspace(max_beta, min_beta, num_groups)

        client_data_sizes = np.zeros(n_clients, dtype=int)
        client_betas = np.zeros(n_clients)

        for g_idx in range(num_groups):
            g_clients = clients_per_group[g_idx]
            g_size = len(g_clients)

            raw_sizes = np.random.lognormal(mean=mean_list[g_idx], sigma=0.5, size=g_size)
            client_data_sizes[g_clients] = raw_sizes
            client_betas[g_clients] = beta_list[g_idx]

        client_data_sizes = (client_data_sizes / client_data_sizes.sum() * N).astype(int)

        remainder = N - client_data_sizes.sum()
        if remainder > 0:
            add_indices = np.random.choice(n_clients, remainder, replace=True)
            for idx in add_indices:
                client_data_sizes[idx] += 1

        net_dataidx_map = {i: np.array([], dtype='int64') for i in range(n_clients)}
        assigned_ids = set()

        for i in range(n_clients):
            N_i = client_data_sizes[i]
            beta_i = client_betas[i]

            if N_i <= 0:
                continue

            proportions = np.random.dirichlet(np.repeat(beta_i, K))

            weights = torch.zeros(N)
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                weights[idx_k] = proportions[k]

            if assigned_ids:
                weights[list(assigned_ids)] = 0.0

            non_assigned_count = (weights > 0).sum().item()
            current_num_data = min(N_i, non_assigned_count)

            if current_num_data <= 0:
                continue

            selected_indices = torch.multinomial(weights, current_num_data, replacement=False).tolist()

            net_dataidx_map[i] = np.array(selected_indices, dtype='int64')
            assigned_ids.update(selected_indices)

        for j in range(n_clients):
            np.random.shuffle(net_dataidx_map[j])

    elif args.partition == "noniid_longtail":
        try:
            K = global_train_dataset.num_classes
        except AttributeError:
            K = len(np.unique(y_train))

        N = n_train
        n_clients = args.n_clients

        imbalance_factor = getattr(args, 'imbalance_factor', 100.0)
        beta_min = getattr(args, 'beta_min', 0.1)
        beta_max = getattr(args, 'beta_max', 5.0)

        decay_rates = (1.0 / imbalance_factor) ** (np.arange(n_clients) / max(1, n_clients - 1))
        client_data_sizes = (decay_rates / decay_rates.sum() * N).astype(int)

        remainder = N - client_data_sizes.sum()
        if remainder > 0:
            add_indices = np.random.choice(n_clients, remainder, replace=True)
            for idx in add_indices:
                client_data_sizes[idx] += 1

        log_sizes = np.log(client_data_sizes + 1)
        min_log = log_sizes.min()
        max_log = log_sizes.max()

        client_betas = []
        for i in range(n_clients):
            if max_log > min_log:
                norm_val = (log_sizes[i] - min_log) / (max_log - min_log)
                mapped_beta = beta_min + norm_val * (beta_max - beta_min)
            else:
                mapped_beta = beta_max
            client_betas.append(mapped_beta)

        net_dataidx_map = {i: np.array([], dtype='int64') for i in range(n_clients)}
        assigned_ids = set()

        for i in range(n_clients):
            N_i = client_data_sizes[i]
            beta_i = client_betas[i]

            if N_i <= 0:
                continue

            proportions = np.random.dirichlet(np.repeat(beta_i, K))

            weights = torch.zeros(N)
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                weights[idx_k] = proportions[k]

            if assigned_ids:
                weights[list(assigned_ids)] = 0.0

            non_assigned_count = (weights > 0).sum().item()
            current_num_data = min(N_i, non_assigned_count)

            if current_num_data <= 0:
                continue

            selected_indices = torch.multinomial(weights, current_num_data, replacement=False).tolist()

            net_dataidx_map[i] = np.array(selected_indices, dtype='int64')
            assigned_ids.update(selected_indices)

        client_indices = list(range(n_clients))
        np.random.shuffle(client_indices)

        shuffled_map = {}
        for new_idx, old_idx in enumerate(client_indices):
            np.random.shuffle(net_dataidx_map[old_idx])
            shuffled_map[new_idx] = net_dataidx_map[old_idx]

        net_dataidx_map = shuffled_map

    else:
        raise ValueError(f"지원하지 않는 파티션 방식입니다: {args.partition}")

    record_net_data_stats(y_train, net_dataidx_map, logger)
    return net_dataidx_map

def get_client_datasets(global_train_dataset, client_data_map, args):
    client_datasets = {}
    for i in range(args.n_clients):
        client_datasets[i] = (data.Subset(global_train_dataset, client_data_map[i]))

    return client_datasets

def get_client_meta_datasets(client_datasets, args):
    client_meta_datasets = {}

    transform = []
    for i in range(args.n_clients):
        client_meta_datasets[i] = (AugmentedDatasetWrapper(client_datasets[i], transform=transform))

    return client_meta_datasets

def get_global_dataloader(global_train_dataset, global_val_dataset, global_test_dataset, args):
    global_train_dataloader = data.DataLoader(dataset=global_train_dataset, batch_size=args.batch_size, drop_last=False, shuffle=True, pin_memory=True, num_workers=args.num_workers)

    global_val_dataloader = None
    if global_val_dataset is not None:

        if isinstance(global_val_dataset, list) or isinstance(global_val_dataset, tuple):
            global_val_dataloader1 = data.DataLoader(dataset=global_val_dataset[0], batch_size=args.test_batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)
            global_val_dataloader2 = data.DataLoader(dataset=global_val_dataset[1], batch_size=args.test_batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)
            global_val_dataloader = [global_val_dataloader1, global_val_dataloader2]
        else:

             global_val_dataloader = data.DataLoader(dataset=global_val_dataset, batch_size=args.test_batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)

    global_test_dataloader = data.DataLoader(dataset=global_test_dataset, batch_size=args.test_batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)

    return global_train_dataloader, global_val_dataloader, global_test_dataloader

def get_client_dataloaders(client_datasets, args):
    dataloaders = {}
    for i in range(args.n_clients):

        if len(client_datasets[i]) > 0:
            client_train_dataloader = data.DataLoader(
                dataset=client_datasets[i],
                batch_size=args.batch_size,
                drop_last=not getattr(args, 'client_keep_last_batch', False),
                shuffle=True,
                pin_memory=True,
                num_workers=args.num_workers,
            )
            dataloaders[i] = client_train_dataloader
        else:

            dataloaders[i] = None
            print(f"Warning: Client {i} has no data, DataLoader set to None.")

    return dataloaders
