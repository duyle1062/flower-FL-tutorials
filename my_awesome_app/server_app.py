"""my-awesome-app: A Flower / PyTorch app."""

from typing import List, Tuple
from flwr.common import Context, ndarrays_to_parameters, Metrics
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from my_awesome_app.task import Net, get_weights, set_weights, test, get_transforms
from datasets import load_dataset
from torch.utils.data import DataLoader
from my_awesome_app.my_strategy import CustomFedAvg
import json


def get_evaluate_fn(testloader, device):
    """Return a callback that evaluates the model on the test set."""

    def evaluate(server_round, parameters_ndarrays, config):
        """Evaluate global model using provided centralised testset"""
        net = Net()
        set_weights(net, parameters_ndarrays)
        net.to(device)
        loss, accuracy = test

        return loss, {"cen_accuracy": accuracy}

    return evaluate


def weighted_average(metrics: list) -> dict:
    """Aggregate accuracy in a weighted manner."""
    total_correct = 0
    total_examples = 0
    for m in metrics:
        # Expecting each m to be a dict with 'accuracy' and 'num_examples'
        if "accuracy" in m and "num_examples" in m:
            total_correct += m["accuracy"] * m["num_examples"]
            total_examples += m["num_examples"]
    return {"accuracy": total_correct / total_examples if total_examples > 0 else 0}


def handle_fit_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Handle metrics from fit method in clients."""
    b_values = []
    for _, m in metrics:
        my_metric_str = m["my_metric"]
        my_metric = json.loads(my_metric_str)
        b_values.append(my_metric["b"])
    return {"max_b": max(b_values)}


def on_fit_config(server_round: int) -> Metrics:
    """Adjust learning rate based on current round."""
    lr = 0.01
    if server_round > 2:
        lr = 0.005
    return {"learning_rate": lr}


def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Initialize model parameters
    ndarrays = get_weights(Net())
    parameters = ndarrays_to_parameters(ndarrays)

    # Load global test set
    testset = load_dataset("zalando-datasets/fashion_mnist")["test"]

    testloader = DataLoader(testset.with_transform(get_transforms()), batch_size=32)

    # Define strategy
    strategy = CustomFedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=handle_fit_metrics,
        on_fit_config_fn=on_fit_config,
        evaluate_fn=get_evaluate_fn(testloader, device="cpu"),
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
