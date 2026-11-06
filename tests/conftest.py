import torch


def pytest_sessionstart(session):
    # Small kernel tests are slower with the host's very large thread pool.
    torch.set_num_threads(2)
