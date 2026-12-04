import torch
import copy

def init_server_optimizers(global_model):
    moment_first = {}
    moment_second = {}
    for key, param in global_model.named_parameters():
        moment_first[key] = torch.zeros_like(param.data)
        moment_second[key] = torch.zeros_like(param.data)
    return moment_first, moment_second

def aggregate_models(args, nets_this_round, fed_avg_freqs, global_w):

    client_ids = list(nets_this_round.keys())

    first_net_id = client_ids[0]
    first_net_para = nets_this_round[first_net_id].state_dict()

    first_freq = fed_avg_freqs[0]

    new_w = {}

    for key in first_net_para:
        param = first_net_para[key]
        if param.dtype == torch.long:
            new_w[key] = (param * first_freq).float()
        else:
            new_w[key] = param * first_freq

    for i in range(1, len(client_ids)):
        net_id = client_ids[i]
        net_para = nets_this_round[net_id].state_dict()

        freq = fed_avg_freqs[i]

        for key in new_w:
            param = net_para[key]
            if param.dtype == torch.long:
                new_w[key] += (param * freq).float()
            else:
                new_w[key] += param * freq

    for key in new_w:
        if 'num_batches_tracked' in key or new_w[key].dtype != global_w[key].dtype:
            if global_w[key].dtype == torch.long:
                new_w[key] = new_w[key].long()

    return new_w

def apply_server_side_optimization(args, global_w, old_w, nets_this_round, fed_avg_freqs, moment_first, moment_second):

    use_fedavgm = (
        args.alg == 'fedavgM'
        or float(getattr(args, 'server_momentum', 0.0)) > 0.0
    )
    if use_fedavgm:
        beta = float(getattr(args, 'server_momentum', 0.0))
        for key in global_w:
            if 'num_batches_tracked' in key or 'running' in key:
                continue

            update_delta = global_w[key] - old_w[key]
            moment_first[key] = beta * moment_first[key] + update_delta
            global_w[key] = old_w[key] + moment_first[key]

        return global_w, moment_first, moment_second

    return global_w, moment_first, moment_second
